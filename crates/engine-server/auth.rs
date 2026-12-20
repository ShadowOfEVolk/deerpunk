//! Player authentication handshakes, independent of transport and game policy.
//!
//! The transport adds its opcode to the bodies here. Both bodies start with a
//! little-endian provider ID. The challenge ends with a 32-byte random nonce;
//! the proof ends with either the local public key and signature or opaque
//! bytes supplied by the external provider.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use deerpunk_engine_api::auth::{AuthId, AUTH_CHALLENGE_LEN, AUTH_MAX_PROOF_LEN};
use ring::digest::{digest, SHA256};
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use zeroize::Zeroizing;

const LOCAL_PROVIDER: u32 = 0;
const MAX_ATTEMPTS: usize = 16 + 4;
const AUTH_TIMEOUT: Duration = Duration::from_secs(15);
const PROVIDER_LEN: usize = size_of::<u32>();
const PUBLIC_KEY_LEN: usize = 32;
const SIGNATURE_LEN: usize = 64;
const SUBJECT_LEN: usize = 16;
const SIGNING_DOMAIN: &[u8] = b"deerpunk player authentication v1\0";
const PROFILE_KEY_FILE: &str = "profile-auth.key";

type Nonce = [u8; AUTH_CHALLENGE_LEN];
type SigningSeed = [u8; 32];

#[derive(Default)]
struct RequestIds(u64);

impl RequestIds {
    fn next(&mut self) -> Option<u64> {
        self.0 = self.0.checked_add(1)?;
        Some(self.0)
    }
}

#[derive(Default)]
enum ClientState {
    #[default]
    Idle,
    Pending {
        request_id: u64,
        nonce: Nonce,
        polled: bool,
    },
    Proof(Vec<u8>),
    Sent,
}

/// Client-side authentication provider and the current handshake, if any.
#[derive(Default)]
pub struct ClientAuth {
    provider: u32,
    state: ClientState,
    requests: RequestIds,
    profile: Option<(PathBuf, Ed25519KeyPair)>,
}

impl ClientAuth {
    /// Selects a provider while idle. Re-registering the current provider is harmless.
    pub fn register(&mut self, provider: u32) -> bool {
        if provider != self.provider && !matches!(self.state, ClientState::Idle) {
            return false;
        }
        self.provider = provider;
        true
    }

    /// Returns the configured provider ID (zero for the local profile).
    pub fn provider(&self) -> u32 {
        self.provider
    }

    /// Starts a handshake for a transport connection. Local profiles sign immediately.
    ///
    /// # Errors
    /// Rejects malformed challenges, provider mismatches, overlapping handshakes,
    /// and failures to load or create the local profile.
    pub fn challenge(
        &mut self,
        gamedir: &Path,
        connection: u64,
        challenge: &[u8],
    ) -> Result<(), String> {
        if !matches!(self.state, ClientState::Idle) {
            return Err("authentication handshake already started".into());
        }
        if challenge.len() != PROVIDER_LEN + AUTH_CHALLENGE_LEN {
            return Err("invalid authentication challenge".into());
        }
        let Some(nonce) = challenge.strip_prefix(self.provider.to_le_bytes().as_slice()) else {
            return Err("authentication provider mismatch".into());
        };
        let nonce = Nonce::try_from(nonce).expect("checked challenge length");

        self.state = if self.provider == LOCAL_PROVIDER {
            let key = self
                .profile_key(gamedir)
                .map_err(|err| format!("cannot load local authentication profile: {err}"))?;
            let signature = key.sign(&signing_message(connection, &nonce));
            ClientState::Proof(packet(
                LOCAL_PROVIDER,
                key.public_key().as_ref(),
                signature.as_ref(),
            ))
        } else {
            ClientState::Pending {
                request_id: self
                    .requests
                    .next()
                    .ok_or("authentication request IDs exhausted")?,
                nonce,
                polled: false,
            }
        };
        Ok(())
    }

    /// Delivers the pending external challenge once, or returns the required buffer size.
    pub fn poll(&mut self, out: &mut [u8]) -> Result<Option<(u64, usize)>, usize> {
        let ClientState::Pending {
            request_id,
            nonce,
            polled,
        } = &mut self.state
        else {
            return Ok(None);
        };
        if *polled {
            return Ok(None);
        }
        let out = out.get_mut(..nonce.len()).ok_or(nonce.len())?;
        out.copy_from_slice(nonce);
        *polled = true;
        Ok(Some((*request_id, nonce.len())))
    }

    /// Supplies an opaque proof for the current, previously polled request.
    pub fn submit(&mut self, request_id: u64, proof: &[u8]) -> bool {
        if !(1..=AUTH_MAX_PROOF_LEN).contains(&proof.len())
            || !matches!(self.state, ClientState::Pending { request_id: id, polled: true, .. } if id == request_id)
        {
            return false;
        }
        self.state = ClientState::Proof(packet(self.provider, proof, &[]));
        true
    }

    /// Takes the proof body once; the transport owns sending it from here.
    pub fn take_proof(&mut self) -> Option<Vec<u8>> {
        let ClientState::Proof(proof) = &mut self.state else {
            return None;
        };
        let proof = std::mem::take(proof);
        self.state = ClientState::Sent;
        Some(proof)
    }

    /// Forgets the current handshake, retaining the provider and cached profile.
    pub fn cancel(&mut self) {
        self.state = ClientState::Idle;
    }

    fn profile_key(&mut self, gamedir: &Path) -> io::Result<&Ed25519KeyPair> {
        if !self.profile.as_ref().is_some_and(|(dir, _)| dir == gamedir) {
            self.profile = Some((gamedir.to_path_buf(), load_profile_key(gamedir)?));
        }
        Ok(&self.profile.as_ref().expect("loaded profile").1)
    }
}

struct ServerAttempt {
    connection: u64,
    nonce: Nonce,
    deadline: Instant,
    state: ServerState,
}

enum ServerState {
    AwaitingProof,
    // Taking the proof in poll marks this request as delivered to the provider.
    External {
        request_id: u64,
        proof: Option<Vec<u8>>,
    },
    Finished(Option<AuthId>),
}

/// Bounded server authentication state for connections not yet admitted as players.
#[derive(Default)]
pub struct ServerAuth {
    provider: u32,
    attempts: Vec<ServerAttempt>,
    requests: RequestIds,
}

impl ServerAuth {
    /// Selects a provider while idle. Re-registering the current provider is harmless.
    pub fn register(&mut self, provider: u32) -> bool {
        if provider != self.provider && !self.attempts.is_empty() {
            return false;
        }
        self.provider = provider;
        true
    }

    /// Issues a fresh challenge for a connection, including reserved loopback ID zero.
    ///
    /// # Errors
    /// Rejects duplicate connections, a full queue, or unavailable secure randomness.
    pub fn begin(&mut self, connection: u64) -> Result<Vec<u8>, String> {
        if self
            .attempts
            .iter()
            .any(|attempt| attempt.connection == connection)
        {
            return Err("authentication handshake already started".into());
        }
        if self.attempts.len() >= MAX_ATTEMPTS {
            return Err("authentication queue is full".into());
        }
        let mut nonce = [0; AUTH_CHALLENGE_LEN];
        fill_random(&mut nonce).map_err(|err| err.to_string())?;
        self.attempts.push(ServerAttempt {
            connection,
            nonce,
            deadline: Instant::now() + AUTH_TIMEOUT,
            state: ServerState::AwaitingProof,
        });
        Ok(packet(self.provider, &nonce, &[]))
    }

    /// Processes the proof body. False means the transport must cancel and disconnect.
    pub fn proof(&mut self, connection: u64, body: &[u8]) -> bool {
        let Some(proof) = body.strip_prefix(self.provider.to_le_bytes().as_slice()) else {
            return false;
        };
        let now = Instant::now();
        let Some(attempt) = self.attempts.iter_mut().find(|attempt| {
            attempt.connection == connection
                && attempt.deadline > now
                && matches!(attempt.state, ServerState::AwaitingProof)
        }) else {
            return false;
        };
        attempt.state = if self.provider == LOCAL_PROVIDER {
            let Some(id) = verify_local_proof(connection, &attempt.nonce, proof) else {
                return false;
            };
            ServerState::Finished(Some(id))
        } else {
            if !(1..=AUTH_MAX_PROOF_LEN).contains(&proof.len()) {
                return false;
            }
            let Some(request_id) = self.requests.next() else {
                return false;
            };
            ServerState::External {
                request_id,
                proof: Some(proof.to_vec()),
            }
        };
        true
    }

    /// Delivers a nonce followed by its opaque proof, or returns the required buffer size.
    pub fn poll(&mut self, out: &mut [u8]) -> Result<Option<(u64, usize)>, usize> {
        let now = Instant::now();
        for attempt in &mut self.attempts {
            if attempt.deadline <= now {
                continue;
            }
            let ServerState::External { request_id, proof } = &mut attempt.state else {
                continue;
            };
            let Some(bytes) = proof.as_deref() else {
                continue;
            };
            let required = attempt.nonce.len() + bytes.len();
            let out = out.get_mut(..required).ok_or(required)?;
            let (nonce_out, proof_out) = out.split_at_mut(attempt.nonce.len());
            nonce_out.copy_from_slice(&attempt.nonce);
            proof_out.copy_from_slice(bytes);
            *proof = None;
            return Ok(Some((*request_id, required)));
        }
        Ok(None)
    }

    /// Accepts a live, previously polled request with a 16-byte provider subject.
    pub fn accept(&mut self, request_id: u64, subject: &[u8]) -> bool {
        let Ok(subject) = <&[u8; SUBJECT_LEN]>::try_from(subject) else {
            return false;
        };
        self.finish(request_id, Some(auth_id(self.provider, subject)))
    }

    /// Rejects a live, previously polled request.
    pub fn reject(&mut self, request_id: u64) -> bool {
        self.finish(request_id, None)
    }

    fn finish(&mut self, request_id: u64, id: Option<AuthId>) -> bool {
        let now = Instant::now();
        let Some(attempt) = self.attempts.iter_mut().find(|attempt| {
            attempt.deadline > now
                && matches!(attempt.state, ServerState::External { request_id: id, proof: None } if id == request_id)
        }) else {
            return false;
        };
        attempt.state = ServerState::Finished(id);
        true
    }

    /// Takes a completed or timed-out result. A missing identity is a rejection.
    pub fn take_result(&mut self) -> Option<(u64, Option<AuthId>)> {
        let now = Instant::now();
        let (index, id) = self
            .attempts
            .iter()
            .enumerate()
            .find_map(|(index, attempt)| match attempt.state {
                ServerState::Finished(id) => Some((index, id)),
                _ if attempt.deadline <= now => Some((index, None)),
                _ => None,
            })?;
        Some((self.attempts.remove(index).connection, id))
    }

    /// Removes the connection's handshake and any undelivered result.
    pub fn cancel(&mut self, connection: u64) {
        self.attempts
            .retain(|attempt| attempt.connection != connection);
    }

    /// Removes all handshakes, preserving the provider and request ID sequence.
    pub fn clear(&mut self) {
        self.attempts.clear();
    }
}

fn packet(provider: u32, first: &[u8], second: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(PROVIDER_LEN + first.len() + second.len());
    body.extend_from_slice(&provider.to_le_bytes());
    body.extend_from_slice(first);
    body.extend_from_slice(second);
    body
}

fn fill_random(bytes: &mut [u8]) -> io::Result<()> {
    SystemRandom::new()
        .fill(bytes)
        .map_err(|_| io::Error::other("secure randomness unavailable"))
}

fn signing_message(
    connection: u64,
    nonce: &Nonce,
) -> [u8; SIGNING_DOMAIN.len() + size_of::<u64>() + AUTH_CHALLENGE_LEN] {
    let mut message = [0; SIGNING_DOMAIN.len() + size_of::<u64>() + AUTH_CHALLENGE_LEN];
    let (domain, payload) = message.split_at_mut(SIGNING_DOMAIN.len());
    let (transport, challenge) = payload.split_at_mut(size_of::<u64>());
    domain.copy_from_slice(SIGNING_DOMAIN);
    transport.copy_from_slice(&connection.to_le_bytes());
    challenge.copy_from_slice(nonce);
    message
}

fn verify_local_proof(connection: u64, nonce: &Nonce, proof: &[u8]) -> Option<AuthId> {
    if proof.len() != PUBLIC_KEY_LEN + SIGNATURE_LEN {
        return None;
    }
    let (public_key, signature) = proof.split_at(PUBLIC_KEY_LEN);
    UnparsedPublicKey::new(&ED25519, public_key)
        .verify(&signing_message(connection, nonce), signature)
        .ok()?;
    let hash = digest(&SHA256, public_key);
    let mut subject = [0; SUBJECT_LEN];
    subject.copy_from_slice(&hash.as_ref()[..SUBJECT_LEN]);
    // UUIDv8 / RFC 9562 variant. The only authority for this subject is its key.
    subject[6] = (subject[6] & 0x0f) | 0x80;
    subject[8] = (subject[8] & 0x3f) | 0x80;
    Some(auth_id(LOCAL_PROVIDER, &subject))
}

fn auth_id(provider: u32, subject: &[u8; SUBJECT_LEN]) -> AuthId {
    let mut id = [0; PROVIDER_LEN + SUBJECT_LEN];
    let (provider_out, subject_out) = id.split_at_mut(PROVIDER_LEN);
    provider_out.copy_from_slice(&provider.to_le_bytes());
    subject_out.copy_from_slice(subject);
    id
}

fn load_profile_key(gamedir: &Path) -> io::Result<Ed25519KeyPair> {
    let configs = gamedir.join("configs");
    let path = configs.join(PROFILE_KEY_FILE);
    match read_profile_key(&path) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        result => return result,
    }

    fs::create_dir_all(&configs)?;
    let mut seed = Zeroizing::new([0; size_of::<SigningSeed>()]);
    fill_random(&mut *seed)?;
    let mut file = tempfile::Builder::new()
        .prefix(".profile-auth-")
        .tempfile_in(&configs)?;
    profile_storage::write_seed(file.as_file_mut(), &seed)?;
    file.as_file().sync_all()?;
    // Publish only a complete key, and adopt the winner if another process got there first.
    match file.persist_noclobber(&path) {
        Ok(_) => signing_key(&seed),
        Err(err) if err.error.kind() == io::ErrorKind::AlreadyExists => read_profile_key(&path),
        Err(err) => Err(err.error),
    }
}

fn read_profile_key(path: &Path) -> io::Result<Ed25519KeyPair> {
    let mut file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "authentication profile is not a regular file",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // tempfile creates regular files with mode 0600. Refuse exposed seeds.
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "authentication profile permissions are not private",
            ));
        }
    }
    let mut seed = Zeroizing::new([0; size_of::<SigningSeed>()]);
    profile_storage::read_seed(&mut file, &mut seed)?;
    signing_key(&seed)
}

fn signing_key(seed: &SigningSeed) -> io::Result<Ed25519KeyPair> {
    Ed25519KeyPair::from_seed_unchecked(seed)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid authentication profile"))
}

#[cfg(not(windows))]
mod profile_storage {
    use super::*;

    pub(super) fn write_seed(file: &mut File, seed: &SigningSeed) -> io::Result<()> {
        file.write_all(seed)
    }

    pub(super) fn read_seed(file: &mut File, seed: &mut SigningSeed) -> io::Result<()> {
        file.read_exact(seed)?;
        if file.read(&mut [0])? != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid authentication profile size",
            ));
        }
        Ok(())
    }
}

#[cfg(windows)]
mod profile_storage {
    use super::*;
    use std::ptr::{null, null_mut};
    use std::slice;
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Cryptography::{
        CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };
    use zeroize::Zeroize;

    const MAX_PROTECTED_SEED_LEN: usize = 4096;

    // Windows gamedirs can inherit other users' read access. DPAPI wraps the seed
    // for the current user instead of relying on the gamedir ACL.
    pub(super) fn write_seed(file: &mut File, seed: &SigningSeed) -> io::Result<()> {
        file.write_all(dpapi(seed, true)?.as_bytes())
    }

    pub(super) fn read_seed(file: &mut File, seed: &mut SigningSeed) -> io::Result<()> {
        let mut input = Vec::new();
        file.take((MAX_PROTECTED_SEED_LEN + 1) as u64)
            .read_to_end(&mut input)?;
        if input.is_empty() || input.len() > MAX_PROTECTED_SEED_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid authentication profile size",
            ));
        }
        let output = dpapi(&input, false)?;
        let bytes = <&SigningSeed>::try_from(output.as_bytes()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid authentication profile size",
            )
        })?;
        seed.copy_from_slice(bytes);
        Ok(())
    }

    struct DpapiBlob(CRYPT_INTEGER_BLOB);

    impl DpapiBlob {
        fn as_bytes(&self) -> &[u8] {
            if self.0.cbData == 0 {
                return &[];
            }
            // SAFETY: A successful DPAPI call allocated and initialized cbData bytes.
            unsafe { slice::from_raw_parts(self.0.pbData, self.0.cbData as usize) }
        }
    }

    impl Drop for DpapiBlob {
        fn drop(&mut self) {
            if !self.0.pbData.is_null() {
                // SAFETY: This blob uniquely owns the live DPAPI allocation, which
                // the API requires freeing with LocalFree. Erase plaintext before freeing.
                unsafe {
                    slice::from_raw_parts_mut(self.0.pbData, self.0.cbData as usize).zeroize();
                    LocalFree(self.0.pbData.cast());
                }
            }
        }
    }

    fn dpapi(bytes: &[u8], protect: bool) -> io::Result<DpapiBlob> {
        let input = CRYPT_INTEGER_BLOB {
            cbData: u32::try_from(bytes.len()).map_err(io::Error::other)?,
            pbData: bytes.as_ptr().cast_mut(),
        };
        let mut output = DpapiBlob(CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: null_mut(),
        });
        // SAFETY: DPAPI reads the live input without modifying it, fills the writable
        // output, and accepts null for each optional argument. Flags disallow UI.
        let ok = unsafe {
            if protect {
                CryptProtectData(
                    &input,
                    null(),
                    null(),
                    null(),
                    null(),
                    CRYPTPROTECT_UI_FORBIDDEN,
                    &mut output.0,
                )
            } else {
                CryptUnprotectData(
                    &input,
                    null_mut(),
                    null(),
                    null(),
                    null(),
                    CRYPTPROTECT_UI_FORBIDDEN,
                    &mut output.0,
                )
            }
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXTERNAL_PROVIDER: u32 = 7;

    #[test]
    fn local_profile_survives_reload_and_proofs_do_not_replay() {
        let gamedir = tempfile::tempdir().unwrap();
        let mut server = ServerAuth::default();
        let mut client = ClientAuth::default();

        let challenge = server.begin(0).unwrap();
        client.challenge(gamedir.path(), 0, &challenge).unwrap();
        let proof = client.take_proof().unwrap();
        assert!(server.proof(0, &proof));
        let (0, Some(id)) = server.take_result().unwrap() else {
            panic!("expected a verified loopback profile");
        };
        assert_eq!(&id[..PROVIDER_LEN], &LOCAL_PROVIDER.to_le_bytes());
        assert_eq!(id[PROVIDER_LEN + 6] >> 4, 8);
        assert_eq!(id[PROVIDER_LEN + 8] >> 6, 2);

        server.begin(0).unwrap();
        assert!(!server.proof(0, &proof));
        server.cancel(0);

        let challenge = server.begin(0).unwrap();
        let mut reloaded = ClientAuth::default();
        reloaded.challenge(gamedir.path(), 0, &challenge).unwrap();
        assert!(server.proof(0, &reloaded.take_proof().unwrap()));
        assert_eq!(server.take_result(), Some((0, Some(id))));
    }

    #[test]
    fn local_proof_rejects_provider_connection_and_public_key_mismatch() {
        let gamedir = tempfile::tempdir().unwrap();
        let other_gamedir = tempfile::tempdir().unwrap();
        let mut server = ServerAuth::default();
        let mut client = ClientAuth::default();
        let mut other = ClientAuth::default();
        let challenge = server.begin(9).unwrap();

        assert!(client.register(EXTERNAL_PROVIDER));
        assert!(client.challenge(gamedir.path(), 9, &challenge).is_err());
        assert!(client.register(LOCAL_PROVIDER));
        client.challenge(gamedir.path(), 8, &challenge).unwrap();
        assert!(!server.proof(9, &client.take_proof().unwrap()));
        client.cancel();
        client.challenge(gamedir.path(), 9, &challenge).unwrap();
        let proof = client.take_proof().unwrap();
        other
            .challenge(other_gamedir.path(), 9, &challenge)
            .unwrap();
        let other_proof = other.take_proof().unwrap();

        let mut invalid = proof.clone();
        invalid[..PROVIDER_LEN].copy_from_slice(&EXTERNAL_PROVIDER.to_le_bytes());
        assert!(!server.proof(9, &invalid));
        invalid = proof.clone();
        invalid[PROVIDER_LEN..PROVIDER_LEN + PUBLIC_KEY_LEN]
            .copy_from_slice(&other_proof[PROVIDER_LEN..PROVIDER_LEN + PUBLIC_KEY_LEN]);
        assert!(!server.proof(9, &invalid));
        invalid = proof.clone();
        invalid.push(0);
        assert!(!server.proof(9, &invalid));
        assert!(server.proof(9, &proof));
        assert!(!server.proof(9, &other_proof));
    }

    #[test]
    fn external_provider_polls_without_consuming_on_short_buffer() {
        let mut server = ServerAuth::default();
        let mut client = ClientAuth::default();
        assert!(server.register(EXTERNAL_PROVIDER));
        assert!(client.register(EXTERNAL_PROVIDER));
        let challenge = server.begin(5).unwrap();
        client.challenge(Path::new(""), 5, &challenge).unwrap();
        assert!(!client.register(LOCAL_PROVIDER));
        assert!(!server.register(LOCAL_PROVIDER));
        assert_eq!(client.poll(&mut []), Err(AUTH_CHALLENGE_LEN));
        let mut nonce = [0; AUTH_CHALLENGE_LEN];
        let (client_request, _) = client.poll(&mut nonce).unwrap().unwrap();
        assert_eq!(client.poll(&mut nonce), Ok(None));
        assert!(!client.submit(client_request, &[]));
        assert!(!client.submit(client_request, &[0; AUTH_MAX_PROOF_LEN + 1]));
        let proof = [0xa5; AUTH_MAX_PROOF_LEN];
        assert!(client.submit(client_request, &proof));
        assert!(!client.submit(client_request, &proof));
        assert!(server.proof(5, &client.take_proof().unwrap()));
        let mut payload = [0; AUTH_CHALLENGE_LEN + AUTH_MAX_PROOF_LEN];
        assert_eq!(server.poll(&mut []), Err(payload.len()));
        let (server_request, len) = server.poll(&mut payload).unwrap().unwrap();
        assert_ne!(server_request, 0);
        assert_eq!(&payload[..AUTH_CHALLENGE_LEN], &nonce);
        assert_eq!(&payload[AUTH_CHALLENGE_LEN..len], &proof);
        assert_eq!(server.poll(&mut payload), Ok(None));
        assert!(!server.accept(server_request, &[0; SUBJECT_LEN - 1]));
        let subject = [0x5a; SUBJECT_LEN];
        assert!(server.accept(server_request, &subject));
        assert!(!server.reject(server_request));
        assert_eq!(
            server.take_result(),
            Some((5, Some(auth_id(EXTERNAL_PROVIDER, &subject))))
        );
    }

    #[test]
    fn cancelled_external_requests_cannot_complete_a_new_handshake() {
        let mut server = ServerAuth::default();
        let mut client = ClientAuth::default();
        assert!(server.register(EXTERNAL_PROVIDER));
        assert!(client.register(EXTERNAL_PROVIDER));
        let mut out = [0; AUTH_CHALLENGE_LEN + 1];
        let exchange = |server: &mut ServerAuth, client: &mut ClientAuth, out: &mut [u8]| {
            let challenge = server.begin(0).unwrap();
            client.challenge(Path::new(""), 0, &challenge).unwrap();
            client.poll(out).unwrap().unwrap().0
        };
        let stale_client = exchange(&mut server, &mut client, &mut out);
        client.cancel();
        server.cancel(0);
        let client_request = exchange(&mut server, &mut client, &mut out);
        assert!(!client.submit(stale_client, &[1]));
        assert!(client.submit(client_request, &[1]));
        assert!(server.proof(0, &client.take_proof().unwrap()));
        let (stale_server, _) = server.poll(&mut out).unwrap().unwrap();
        server.clear();
        client.cancel();

        let client_request = exchange(&mut server, &mut client, &mut out);
        assert!(client.submit(client_request, &[2]));
        assert!(server.proof(0, &client.take_proof().unwrap()));
        let (server_request, _) = server.poll(&mut out).unwrap().unwrap();
        assert!(!server.accept(stale_server, &[0; SUBJECT_LEN]));
        assert!(server.reject(server_request));
        assert_eq!(server.take_result(), Some((0, None)));
    }

    #[test]
    fn expired_external_work_cannot_be_polled_or_accepted() {
        let mut server = ServerAuth::default();
        assert!(server.register(EXTERNAL_PROVIDER));
        let proof = packet(EXTERNAL_PROVIDER, &[1], &[]);
        for connection in 1..=3 {
            server.begin(connection).unwrap();
        }
        assert!(server.proof(1, &proof));
        let mut buffer = [0; AUTH_CHALLENGE_LEN + 1];
        let (request, _) = server.poll(&mut buffer).unwrap().unwrap();
        assert!(server.proof(2, &proof));
        for attempt in &mut server.attempts {
            attempt.deadline = Instant::now();
        }

        assert!(!server.accept(request, &[0; SUBJECT_LEN]));
        assert_eq!(server.poll(&mut buffer), Ok(None));
        assert!(!server.proof(3, &proof));
        for connection in 1..=3 {
            assert_eq!(server.take_result(), Some((connection, None)));
        }
        assert_eq!(server.take_result(), None);
    }

    #[test]
    fn handshake_capacity_recovers_when_a_connection_is_cancelled() {
        let mut server = ServerAuth::default();
        for connection in 0..20 {
            server.begin(connection).unwrap();
        }
        assert!(server.begin(20).is_err());
        server.cancel(4);
        assert!(server.begin(0).is_err());
        assert!(server.begin(20).is_ok());
    }
}
