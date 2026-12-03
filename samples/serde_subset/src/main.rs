#![no_std]
#![allow(unused)]

#[lang = "sized"]
trait CoreSized {}

#[lang = "copy"]
trait CoreCopy {}

#[lang = "manually_drop"]
struct CoreManuallyDrop {
    raw: i32,
}

trait Serialize {
    fn serialize(&self) -> i32;
}

trait Deserialize<'de> {
    fn deserialize() -> Self;
}

#[derive(Copy, Clone, Serialize, Deserialize)]
struct PacketHeader {
    version: i32,
    #[serde(rename = "channel_id")]
    channel: i32,
    #[serde(skip)]
    secret_nonce: i32,
    flags: i32,
}

#[derive(Copy, Clone, Serialize, Deserialize)]
enum FrameKind {
    Heartbeat,
    Telemetry(i32, i32),
    #[serde(skip)]
    InternalDiag(i32),
}

trait ByteCursor {
    type Chunk<'a> where Self: 'a;
    fn remaining(&self) -> usize;
    fn next_word(&mut self) -> i32;
    fn peek_chunk<'a>(&'a self) -> Self::Chunk<'a>;
    fn take_chunk<'a>(&'a mut self) -> Self::Chunk<'a>;
}

struct RingCursor {
    buf: [i32; 8],
    pos: usize,
    len: usize,
}

impl RingCursor {
    fn from_pair(a: i32, b: i32, c: i32, d: i32) -> Self {
        Self {
            buf: [a, b, c, d, 0, 0, 0, 0],
            pos: 0,
            len: 4,
        }
    }
}

impl ByteCursor for RingCursor {
    type Chunk<'a> = &'a i32 where Self: 'a;

    fn remaining(&self) -> usize {
        self.len - self.pos
    }

    fn next_word(&mut self) -> i32 {
        if self.pos < self.len {
            let v = self.buf[self.pos];
            self.pos += 1;
            v
        } else {
            -1
        }
    }

    fn peek_chunk<'a>(&'a self) -> Self::Chunk<'a> {
        if self.pos < self.len {
            &self.buf[self.pos]
        } else {
            &self.buf[0]
        }
    }

    fn take_chunk<'a>(&'a mut self) -> Self::Chunk<'a> {
        let mut idx = 0usize;
        if self.pos < self.len {
            idx = self.pos;
            self.pos += 1;
        }
        &self.buf[idx]
    }
}

trait PacketCodec {
    type Encoded;
    fn encode_header(&self, h: PacketHeader) -> Self::Encoded;
}

struct XorCodec {
    mask: i32,
}

impl PacketCodec for XorCodec {
    type Encoded = i32;

    fn encode_header(&self, h: PacketHeader) -> Self::Encoded {
        (h.version * 16 + h.channel * 4 + h.flags) ^ self.mask
    }
}

fn decode_via_hrtb<T>(salt: i32) -> (T, i32)
where
    T: Serialize,
    for<'de> T: Deserialize<'de>,
{
    let val = T::deserialize();
    let fields = val.serialize();
    (val, fields * 10 + salt)
}

fn inspect_cursor_head<C: ByteCursor + 'static>(cursor: &C, chunk: <C as ByteCursor>::Chunk<'static>) -> usize {
    let _ = chunk;
    cursor.remaining()
}

trait WriteSink {
    fn write_word(&mut self, w: i32) -> i32;
    fn written_count(&self) -> i32;
    fn checksum(&self) -> i32;
}

struct StackFixedSink {
    slots: [i32; 8],
    len: usize,
}

impl StackFixedSink {
    fn new() -> Self {
        Self {
            slots: [0; 8],
            len: 0,
        }
    }
}

impl WriteSink for StackFixedSink {
    fn write_word(&mut self, w: i32) -> i32 {
        if self.len < 8 {
            self.slots[self.len] = w;
            self.len += 1;
            1
        } else {
            0
        }
    }

    fn written_count(&self) -> i32 {
        self.len as i32
    }

    fn checksum(&self) -> i32 {
        let mut acc = 0i32;
        let mut i = 0usize;
        while i < self.len {
            acc += self.slots[i] * ((i as i32) + 1);
            i += 1;
        }
        acc
    }
}

struct OwnedVecSink {
    items: Vec<i32>,
    bias: i32,
}

impl OwnedVecSink {
    fn new(bias: i32) -> Self {
        Self {
            items: Vec::new(),
            bias,
        }
    }
}

impl WriteSink for OwnedVecSink {
    fn write_word(&mut self, w: i32) -> i32 {
        self.items.push(w + self.bias);
        1
    }

    fn written_count(&self) -> i32 {
        self.items.len() as i32
    }

    fn checksum(&self) -> i32 {
        let mut acc = 0i32;
        let mut i = 0usize;
        while i < self.items.len() {
            acc += self.items[i];
            i += 1;
        }
        acc
    }
}

fn emit_to_sink<T: Serialize>(item: &T, sink: &mut dyn WriteSink, extra: i32) -> i32 {
    let fcount = item.serialize();
    let _ = sink.write_word(fcount + extra);
    sink.checksum()
}

fn apply_accum<F: FnMut(i32) -> i32>(mut f: F, a: i32, b: i32) -> i32 {
    let first = f(a);
    let second = f(b);
    first + second
}

struct FrameYield {
    rem: i32,
    val: i32,
}

impl Future for FrameYield {
    type Output = i32;

    fn poll(self: Pin<&mut Self>, cx: &mut Context) -> Poll<i32> {
        let this = unsafe { self.get_unchecked_mut() };
        if this.rem == 0 {
            Poll::Ready(this.val)
        } else {
            this.rem -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

fn waker_clone(data: *const ()) -> RawWaker {
    RawWaker::new(data, core::ptr::null::<RawWakerVTable>())
}
fn waker_wake(data: *const ()) {
    let p = data as *mut i32;
    unsafe { *p += 1; }
}
fn waker_wake_by_ref(data: *const ()) {
    let p = data as *mut i32;
    unsafe { *p += 1; }
}
fn waker_drop(_data: *const ()) {}

fn block_on_counted<F: Future>(mut fut: F, wake_hits: &mut i32) -> F::Output {
    let vt = RawWakerVTable::new(waker_clone, waker_wake, waker_wake_by_ref, waker_drop);
    let raw = RawWaker::new((&raw mut *wake_hits) as *const (), &raw const vt);
    let waker = unsafe { Waker::from_raw(raw) };
    let mut cx = Context::from_waker(&waker);
    loop {
        let pinned = unsafe { Pin::new_unchecked(&mut fut) };
        match F::poll(pinned, &mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => {}
        }
    }
}

async fn decode_stage(seed: i32) -> i32 {
    FrameYield { rem: 1, val: seed + 5 }.await
}

async fn decode_packet(hdr: PacketHeader, op_score: i32) -> i32 {
    let a = decode_stage(hdr.version + op_score).await;
    let moved_bias = hdr.channel * 2 + hdr.flags;
    let tail = async move {
        let b = FrameYield { rem: 2, val: moved_bias + 7 }.await;
        b + 3
    };
    let c = tail.await;
    a + c
}

fn main() -> i32 {
    let hdr = PacketHeader {
        version: 2,
        channel: 5,
        secret_nonce: 99,
        flags: 3,
    };
    let op_tel = FrameKind::Telemetry(10, 20);
    let op_skip = FrameKind::InternalDiag(77);
    let ser_scores = hdr.serialize() + op_tel.serialize() + op_skip.serialize();

    let (de_hdr, hrtb_hdr_score) = decode_via_hrtb::<PacketHeader>(4);
    let (de_op, hrtb_op_score) = decode_via_hrtb::<FrameKind>(6);
    let de_op_ser = de_op.serialize();

    let codec = XorCodec { mask: 0x0F };
    let encoded_hdr = codec.encode_header(hdr);

    let mut cursor = RingCursor::from_pair(11, 22, 33, 44);
    let peek0 = *cursor.peek_chunk();
    let w0 = *cursor.take_chunk();
    let w1 = cursor.next_word();
    let rem_after = inspect_cursor_head(&cursor, &1);

    let mut stack_sink = StackFixedSink::new();
    let mut owned_sink = OwnedVecSink::new(10);
    let s1 = emit_to_sink(&hdr, &mut stack_sink, 5);
    let s2 = emit_to_sink(&op_tel, &mut stack_sink, 9);
    let o1 = emit_to_sink(&hdr, &mut owned_sink, 5);
    let o2 = emit_to_sink(&de_hdr, &mut owned_sink, 9);
    let dyn_total = s1 + s2 + o1 + o2 + stack_sink.written_count() + owned_sink.written_count();

    let mut acc_state = 10i32;
    let accum_res = apply_accum(
        |d: i32| -> i32 {
            acc_state += d;
            acc_state
        },
        4,
        6,
    );
    let mul = 3i32;
    let bias = 7i32;
    let move_fn = move |x: i32| -> i32 { x * mul + bias };
    let move_res = move_fn(5);

    let pipe_vec = vec![1i32, 2, 3, 4, 5, 6];
    let pipe_sum: i32 = pipe_vec
        .iter()
        .copied()
        .filter(|&x| x % 2 == 0)
        .map(|x| x * 3 + 1)
        .sum();

    let mut wake_hits = 0i32;
    let async_val = block_on_counted(decode_packet(hdr, ser_scores), &mut wake_hits);

    let final_code = (ser_scores
        + hrtb_hdr_score
        + hrtb_op_score
        + de_op_ser
        + encoded_hdr
        + peek0
        + w0
        + w1
        + (rem_after as i32)
        + dyn_total
        + accum_res
        + move_res
        + pipe_sum
        + async_val
        + wake_hits)
        % 100;

    println!(
        "serde_subset ser={} hrtb=({},{},{}) enc={} gat=({},{},{},{}) dyn={} clo=({},{}) pipe={} async=({},{}) exit={}",
        ser_scores,
        hrtb_hdr_score,
        hrtb_op_score,
        de_op_ser,
        encoded_hdr,
        peek0,
        w0,
        w1,
        rem_after,
        dyn_total,
        accum_res,
        move_res,
        pipe_sum,
        async_val,
        wake_hits,
        final_code
    );

    final_code
}
