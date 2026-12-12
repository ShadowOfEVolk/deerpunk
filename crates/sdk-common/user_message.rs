use std::panic::{catch_unwind, AssertUnwindSafe, UnwindSafe};

/// Register a typed client UserMessage handler.
///
/// Takes an `&EngineApi`, a `#[user_message]` type and a non-capturing closure or
/// function accepting the decoded message by value. The engine stores only an
/// FFI function pointer, so the handler cannot capture local variables. For a
/// borrowing message type, pass `Message<'_>`; the decoded payload is valid only
/// during the handler call. Null payloads and payloads rejected by the codec
/// are ignored. Unwinding panics are contained at the callback boundary;
/// `panic = "abort"` still aborts. Returns the result of `api.net.um_hook`.
///
/// ```
/// use deerpunk_engine_sdk::{hook_user_message, user_message, EngineApi};
///
/// #[user_message]
/// struct Ping { origin: [f32; 3] }
///
/// fn hook_ping(api: &EngineApi) -> Result<(), String> {
///     hook_user_message!(api, Ping, |msg| {
///         let [x, y, z] = msg.origin;
///         // Use the decoded coordinates here.
///         let _ = (x, y, z);
///     })
/// }
/// ```
#[macro_export]
macro_rules! hook_user_message {
    ($api:expr, $message:ty, $handler:expr $(,)?) => {{
        extern "C" fn trampoline(
            _name: *const ::core::primitive::u8,
            _name_len: ::core::primitive::usize,
            data: *const ::core::primitive::u8,
            data_len: ::core::primitive::usize,
        ) {
            let callback = |bytes: &[::core::primitive::u8]| {
                if let ::core::option::Option::Some(message) = <$message>::decode(bytes) {
                    let handler: fn($message) = $handler;
                    handler(message);
                }
            };
            let expected_size = <$message>::__USER_MESSAGE_EXPECTED_SIZE;
            // SAFETY: The engine owns the payload and keeps it readable for this
            // callback. Dispatch checks null and length before borrowing it.
            unsafe {
                $crate::__dispatch_user_message(data, data_len, expected_size, callback);
            }
        }
        ($api)
            .net
            .um_hook(<$message>::__USER_MESSAGE_NAME, trampoline)
    }};
}

#[doc(hidden)]
/// # Safety
/// If the pointer and length pass the checks below, the caller must provide `len`
/// readable bytes in one allocation, stable until the callback returns.
pub unsafe fn __dispatch_user_message(
    data: *const u8,
    len: usize,
    expected_size: Option<usize>,
    callback: impl FnOnce(&[u8]) + UnwindSafe,
) {
    if data.is_null()
        || expected_size.is_some_and(|size| len != size)
        || len > isize::MAX as usize
        || data.addr().checked_add(len).is_none()
    {
        return;
    }
    // SAFETY: The caller guarantees the payload's allocation and lifetime.
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    if let Err(payload) = catch_unwind(|| callback(bytes)) {
        // A user-defined panic payload can panic in Drop, too.
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
            std::mem::forget(payload);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::__dispatch_user_message;
    use std::sync::atomic::{AtomicU8, Ordering};

    #[test]
    fn dispatch_rejects_malformed_payload_before_reading() {
        let observed = AtomicU8::new(0);
        let record = |data: &[u8]| observed.store(data[0], Ordering::Relaxed);
        let bytes = [42, 17];
        let expected_size = Some(bytes.len());
        // SAFETY: Only the matching non-null length is read; `bytes` is still live.
        unsafe {
            __dispatch_user_message(std::ptr::null(), bytes.len(), expected_size, record);
            __dispatch_user_message(bytes.as_ptr(), 1, expected_size, record);
            __dispatch_user_message(bytes.as_ptr(), 3, expected_size, record);
            assert_eq!(observed.load(Ordering::Relaxed), 0);
            __dispatch_user_message(bytes.as_ptr(), bytes.len(), expected_size, record);
        }
        assert_eq!(observed.load(Ordering::Relaxed), 42);
    }

    #[test]
    fn variable_dispatch_rejects_null_and_overflowing_ranges() {
        let observed = AtomicU8::new(0);
        let record = |data: &[u8]| observed.store(data.len() as u8 + 1, Ordering::Relaxed);
        let bytes = [42, 17];
        // SAFETY: Only the final two ranges pass the bounds checks, and both borrow `bytes`.
        unsafe {
            __dispatch_user_message(std::ptr::null(), 0, None, record);
            __dispatch_user_message(bytes.as_ptr(), isize::MAX as usize + 1, None, record);
            __dispatch_user_message(std::ptr::without_provenance(usize::MAX), 2, None, record);
            assert_eq!(observed.load(Ordering::Relaxed), 0);
            __dispatch_user_message(bytes.as_ptr(), 0, None, record);
            assert_eq!(observed.load(Ordering::Relaxed), 1);
            __dispatch_user_message(bytes.as_ptr(), bytes.len(), None, record);
        }
        assert_eq!(observed.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn dispatch_contains_panicking_handler_and_payload() {
        struct PanicOnDrop;
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                panic!("test panic payload destructor");
            }
        }

        let bytes = [42];
        // SAFETY: `bytes` is readable and kept alive for the callback.
        let result = std::panic::catch_unwind(|| unsafe {
            __dispatch_user_message(bytes.as_ptr(), bytes.len(), Some(bytes.len()), |_| {
                std::panic::panic_any(PanicOnDrop);
            });
        });
        assert!(result.is_ok());
    }
}
