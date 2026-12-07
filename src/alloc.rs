//! 큰 버퍼를 OS에 돌려주지 않고 재사용하는 선택형 전역 할당기.
//!
//! 텐서 연산은 같은 크기의 큰 버퍼를 매 스텝 만들고 버립니다. Windows 기본 힙은 이런 블록을
//! 해제할 때마다 OS에 반환하고 다시 받을 때 페이지 폴트를 치르므로, 학습 시간의 상당 부분이
//! 할당에 쓰입니다 (측정: 트랜스포머 학습 스텝 13.6ms → 7.2ms, CNN 학습 스텝 11.4ms → 5.4ms).
//!
//! 라이브러리가 전역 할당기를 강제할 수는 없으므로, 실행 파일의 `main.rs`에서 직접 켭니다:
//!
//! ```
//! #[global_allocator]
//! static ALLOC: rustgears::alloc::PooledAllocator = rustgears::alloc::PooledAllocator;
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;

/// 이 크기 이상의 블록만 재사용합니다. Windows 힙이 빠른 경로로 처리하는 상한(16KB)에 맞춘 값으로,
/// 그보다 작은 블록은 시스템 할당기가 이미 빠릅니다 (측정: 64KB 기준일 때 56KB 버퍼를 이미지마다
/// 할당하는 전치 합성곱 순전파가 0.34ms, 16KB 기준에서 0.17ms).
const MIN_BYTES: usize = 16 * 1024;
/// 보관할 수 있는 해제 블록 개수.
const SLOTS: usize = 512;
/// 보관 중인 해제 블록의 총량 상한.
// shortcut: 512MB 고정, 메모리가 빠듯한 환경에서 문제가 되면 설정값으로 노출
const MAX_CACHED_BYTES: usize = 512 << 20;

/// 해제된 블록 하나 (`ptr == 0`이면 빈 칸). 포인터는 `Send`가 아니라 정수로 보관합니다.
#[derive(Clone, Copy)]
struct Block {
    ptr: usize,
    size: usize,
    align: usize,
}

struct Cache {
    blocks: [Block; SLOTS],
    bytes: usize,
    next_evict: usize,
}

static CACHE: Mutex<Cache> = Mutex::new(Cache { blocks: [Block { ptr: 0, size: 0, align: 0 }; SLOTS], bytes: 0, next_evict: 0 });

fn cache() -> std::sync::MutexGuard<'static, Cache> {
    // 잠금 구간에서는 패닉이 날 수 없지만, 할당기 안에서 unwrap으로 죽지 않도록 poison은 무시
    CACHE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// 크기와 정렬이 정확히 같은 해제 블록을 꺼냅니다.
fn take(layout: Layout) -> Option<*mut u8> {
    let mut cache = cache();
    let slot = cache.blocks.iter().position(|b| b.ptr != 0 && b.size == layout.size() && b.align == layout.align())?;
    let ptr = cache.blocks[slot].ptr;
    cache.blocks[slot].ptr = 0;
    cache.bytes -= layout.size();
    Some(ptr as *mut u8)
}

/// 해제 블록을 보관합니다. 자리가 없거나 상한을 넘으면 오래된 블록부터 시스템에 반환합니다.
///
/// # Safety
/// `ptr`은 `layout`으로 `System`에서 할당된 블록이어야 하고, `layout.size() <= MAX_CACHED_BYTES`여야 합니다.
unsafe fn put(ptr: *mut u8, layout: Layout) {
    let mut cache = cache();
    loop {
        let free = cache.blocks.iter().position(|b| b.ptr == 0);
        if let (Some(slot), true) = (free, cache.bytes + layout.size() <= MAX_CACHED_BYTES) {
            cache.blocks[slot] = Block { ptr: ptr as usize, size: layout.size(), align: layout.align() };
            cache.bytes += layout.size();
            return;
        }
        let start = cache.next_evict;
        let Some(victim) = (0..SLOTS).map(|i| (start + i) % SLOTS).find(|&i| cache.blocks[i].ptr != 0) else {
            // 보관 중인 블록이 없으면 위 조건이 참이라 도달하지 않지만, 그래도 안전하게 시스템에 반환
            System.dealloc(ptr, layout);
            return;
        };
        let old = cache.blocks[victim];
        cache.blocks[victim].ptr = 0;
        cache.bytes -= old.size;
        cache.next_evict = (victim + 1) % SLOTS;
        // SAFETY: 보관된 블록은 모두 (size, align) 그대로 System에서 할당된 것
        System.dealloc(old.ptr as *mut u8, Layout::from_size_align_unchecked(old.size, old.align));
    }
}

/// 16KB 이상의 해제 블록을 최대 512MB까지 보관했다가 같은 크기 요청에 다시 내주는 전역 할당기.
/// 그 밖의 요청은 모두 시스템 할당기로 넘깁니다. 사용법은 [모듈 문서](self)를 참고하십시오.
pub struct PooledAllocator;

// SAFETY: 모든 블록은 요청된 layout 그대로 `System`에서 할당되며, 재사용은 (size, align)이
// 정확히 같은 요청에만 이뤄지므로 `System`의 계약이 그대로 유지됩니다.
unsafe impl GlobalAlloc for PooledAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= MIN_BYTES {
            if let Some(ptr) = take(layout) {
                return ptr;
            }
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= MIN_BYTES {
            if let Some(ptr) = take(layout) {
                ptr.write_bytes(0, layout.size());
                return ptr;
            }
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if (MIN_BYTES..=MAX_CACHED_BYTES).contains(&layout.size()) {
            put(ptr, layout);
        } else {
            System.dealloc(ptr, layout);
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // 재사용 블록도 원래 System에서 같은 layout으로 받은 것이므로 그대로 넘겨도 됨
        System.realloc(ptr, layout, new_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freed_blocks_are_reused_within_the_byte_limit_and_small_blocks_pass_through() {
        let alloc = PooledAllocator;
        // 다른 테스트와 겹치지 않을 크기
        let layout = Layout::from_size_align(3 * 1024 * 1024 + 24, 8).unwrap();
        unsafe {
            let first = alloc.alloc(layout);
            assert!(!first.is_null());
            first.write_bytes(0xAB, layout.size());
            alloc.dealloc(first, layout);

            let second = alloc.alloc_zeroed(layout);
            assert_eq!(second, first, "same-size request should reuse the freed block");
            assert!(std::slice::from_raw_parts(second, layout.size()).iter().all(|&b| b == 0));
            alloc.dealloc(second, layout);

            // 정렬이 다르면 재사용하지 않음
            let other = Layout::from_size_align(layout.size(), 64).unwrap();
            let third = alloc.alloc(other);
            assert_ne!(third, first);
            alloc.dealloc(third, other);

            let small = Layout::from_size_align(256, 8).unwrap();
            let p = alloc.alloc(small);
            alloc.dealloc(p, small);
            assert!(cache().blocks.iter().all(|b| b.size != 256 || b.ptr == 0));

            // 상한을 넘겨 담을 수는 없음: 둘 다 해제하면 먼저 넣은 블록을 시스템에 반환
            let huge = Layout::from_size_align(MAX_CACHED_BYTES / 2 + 4096, 8).unwrap();
            let (a, b) = (alloc.alloc(huge), alloc.alloc(huge));
            assert!(!a.is_null() && !b.is_null());
            alloc.dealloc(a, huge);
            alloc.dealloc(b, huge);
            assert!(cache().bytes <= MAX_CACHED_BYTES);
        }
    }

}
