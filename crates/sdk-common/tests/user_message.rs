use deerpunk_engine_sdk::{hook_user_message, user_message, EngineApi};
use std::cell::Cell;

#[user_message]
pub struct Ping {
    pub origin: [f32; 3],
}

#[user_message(size = -1)]
#[derive(Debug, PartialEq)]
struct Mixed {
    tag: u8,
    offsets: [[i16; 2]; 2],
    range: u32,
}

#[test]
fn ping_preserves_exact_float_bits() {
    let bytes = [0, 0, 128, 63, 0, 0, 0, 128, 42, 0, 192, 127];
    let ping = Ping {
        origin: [1.0, -0.0, f32::from_bits(0x7fc0_002a)],
    };
    let encoded: [u8; 12] = ping.encode();
    assert_eq!(encoded, bytes);
    assert_eq!(
        Ping::decode(&bytes).unwrap().origin.map(f32::to_bits),
        [0x3f80_0000, 0x8000_0000, 0x7fc0_002a],
    );
}

#[test]
fn mixed_fields_and_nested_arrays_have_no_wire_padding() {
    let bytes = [7, 254, 255, 52, 18, 0, 128, 255, 127, 120, 86, 52, 18];
    let message = Mixed {
        tag: 7,
        offsets: [[-2, 0x1234], [i16::MIN, i16::MAX]],
        range: 0x1234_5678,
    };
    assert_eq!(message.encode(), bytes);
    assert_eq!(Mixed::decode(&bytes), Some(message));
    assert_eq!(Mixed::decode(&[]), None);
    assert_eq!(Mixed::decode(&bytes[..12]), None);
    assert_eq!(Mixed::decode(&[0; 14]), None);
}

#[user_message(custom, name = "BorrowedBytes", size = -1)]
struct Borrowed<'a>(&'a [u8]);

impl<'a> Borrowed<'a> {
    fn encode(&self) -> &'a [u8] {
        self.0
    }

    fn decode(bytes: &'a [u8]) -> Option<Self> {
        (bytes.first() == Some(&7)).then_some(Self(bytes))
    }
}

const COUNTER_SIZE: usize = 2;

#[user_message(custom, fallible, size = COUNTER_SIZE)]
enum Counter {
    Value(u16),
    Invalid,
}

impl Counter {
    fn encode(&self) -> Option<[u8; COUNTER_SIZE]> {
        match self {
            Self::Value(value) => Some(value.to_be_bytes()),
            Self::Invalid => None,
        }
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        Some(Self::Value(u16::from_be_bytes(bytes.try_into().ok()?)))
    }
}

type Hook = extern "C" fn(*const u8, usize, *const u8, usize);

#[derive(Default)]
struct MessageHost {
    registrations: Vec<(Vec<u8>, i16)>,
    sends: Vec<(i32, Vec<u8>, Vec<u8>)>,
    hooks: Vec<(Vec<u8>, Hook)>,
}

impl MessageHost {
    fn api(&mut self) -> EngineApi {
        EngineApi::new(std::ptr::from_mut(self).cast(), resolve)
    }

    fn deliver(&self, index: usize, bytes: &[u8]) {
        let (name, hook) = &self.hooks[index];
        hook(name.as_ptr(), name.len(), bytes.as_ptr(), bytes.len());
    }
}

extern "C" fn resolve(name: *const u8, len: usize) -> *const () {
    // SAFETY: EngineApi passes a readable method name for the duration of resolution.
    match unsafe { std::slice::from_raw_parts(name, len) } {
        b"v1:net:msg_register" => register as *const (),
        b"v1:net:msg_send" => send as *const (),
        b"v1:net:msg_hook" => hook as *const (),
        // Construction resolves all methods; this test invokes only the three above.
        _ => unused_method as *const (),
    }
}

extern "C" fn unused_method() {
    std::process::abort();
}

extern "C" fn register(ctx: *mut u8, name: *const u8, len: usize, size: i16) -> i32 {
    // SAFETY: The test owns the host, and EngineApi keeps the name readable for the call.
    unsafe {
        let host = &mut *ctx.cast::<MessageHost>();
        host.registrations
            .push((std::slice::from_raw_parts(name, len).to_vec(), size));
        host.registrations.len() as i32
    }
}

extern "C" fn send(
    ctx: *mut u8,
    dest: i32,
    name: *const u8,
    name_len: usize,
    bytes: *const u8,
    len: usize,
) -> i32 {
    // SAFETY: The test owns the host, and EngineApi keeps both slices readable for the call.
    unsafe {
        let host = &mut *ctx.cast::<MessageHost>();
        let name = std::slice::from_raw_parts(name, name_len);
        let bytes = std::slice::from_raw_parts(bytes, len);
        host.sends.push((dest, name.to_vec(), bytes.to_vec()));
    }
    0
}

extern "C" fn hook(ctx: *mut u8, name: *const u8, len: usize, callback: Hook) -> i32 {
    // SAFETY: The test owns the host, and EngineApi keeps the name readable for the call.
    unsafe {
        let host = &mut *ctx.cast::<MessageHost>();
        host.hooks
            .push((std::slice::from_raw_parts(name, len).to_vec(), callback));
    }
    0
}

#[test]
fn hooks_borrow_variable_payload_and_keep_derived_size_validation() {
    thread_local! {
        static BORROWED: Cell<usize> = const { Cell::new(0) };
        static MIXED: Cell<u32> = const { Cell::new(0) };
        static COUNTER: Cell<u16> = const { Cell::new(0) };
    }

    let mut host = MessageHost::default();
    let api = host.api();
    hook_user_message!(&api, Borrowed<'_>, |msg| BORROWED
        .set(msg.0.as_ptr().addr()))
    .unwrap();
    hook_user_message!(&api, Mixed, |msg| MIXED.set(msg.range)).unwrap();
    hook_user_message!(&api, Counter, |msg| {
        if let Counter::Value(value) = msg {
            COUNTER.set(value);
        }
    })
    .unwrap();

    host.deliver(0, &[6, 10, 20]);
    assert_eq!(BORROWED.get(), 0);
    let payload = [7u8, 10, 20];
    host.deliver(0, &payload);
    assert_eq!(BORROWED.get(), payload.as_ptr().addr());
    assert_eq!(host.hooks[0].0.as_slice(), b"BorrowedBytes");

    let mixed = Mixed {
        tag: 0,
        offsets: [[0; 2]; 2],
        range: 42,
    }
    .encode();
    host.deliver(1, &mixed[..mixed.len() - 1]);
    assert_eq!(MIXED.get(), 0);
    host.deliver(1, &mixed);
    assert_eq!(MIXED.get(), 42);

    host.deliver(2, &[12]);
    assert_eq!(COUNTER.get(), 0);
    host.deliver(2, &[12, 34]);
    assert_eq!(COUNTER.get(), 0x0c22);
}

#[test]
fn custom_sends_keep_payload_destination_and_registration_metadata() {
    let mut host = MessageHost::default();
    let api = host.api();
    Borrowed::register(&api).unwrap();
    Counter::register(&api).unwrap();
    Mixed::register(&api).unwrap();

    Borrowed(&[7, 8, 9]).send_to(&api, 3).unwrap();
    Borrowed::broadcast_encoded(&api, &[7, 20]).unwrap();
    Counter::Value(0x1020).broadcast(&api).unwrap();
    Counter::send_encoded_to(&api, 0, &[0x30, 0x40]).unwrap();
    assert!(Counter::Invalid.send_to(&api, 0).is_err());
    assert!(Counter::Invalid.broadcast(&api).is_err());
    assert!(Counter::send_encoded_to(&api, i32::MAX as u32, &[0, 0]).is_err());

    assert_eq!(
        host.registrations,
        [
            (b"BorrowedBytes".to_vec(), -1),
            (b"Counter".to_vec(), 2),
            (b"Mixed".to_vec(), -1),
        ],
    );
    assert_eq!(
        host.sends,
        [
            (4, b"BorrowedBytes".to_vec(), vec![7, 8, 9]),
            (0, b"BorrowedBytes".to_vec(), vec![7, 20]),
            (0, b"Counter".to_vec(), vec![0x10, 0x20]),
            (1, b"Counter".to_vec(), vec![0x30, 0x40]),
        ],
    );
}
