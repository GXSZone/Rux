// Comprehensive benchmark crate compiling identically with `cargo run` / `rustc -O`
// and `rux build samples/telemetry_engine --opt` (verified output byte-for-byte parity).

mod codec;

use crate::codec::{verify_packet_frame, weighted_telemetry_hash, SensorCluster};

#[derive(Copy, Clone)]
struct PacketRecord {
    channel: i32,
    seq: i32,
    payload: i32,
}

#[derive(Copy, Clone)]
struct Envelope<T> {
    tag: i32,
    inner: T,
}

impl<T> Envelope<T> {
    fn wrap(tag: i32, inner: T) -> Self {
        Envelope { tag, inner }
    }
}

enum DecodeStatus<T> {
    Rejected,
    Accepted(T),
}

fn eval_batch_step(raw_val: i32, ch: i32, seq: i32) -> Result<i32, i32> {
    let checked = verify_packet_frame(ch, seq, raw_val, 255)?;
    Ok(checked + ch)
}

fn main() {
    let mut records: Vec<PacketRecord> = Vec::new();
    for i in 0..1120 {
        records.push(PacketRecord {
            channel: i % 8,
            seq: i,
            payload: i * 5 + 3,
        });
    }
    records[7] = PacketRecord {
        channel: 3,
        seq: 77,
        payload: 888,
    };

    let gain = 3;
    let bias = 17;
    let calibrate = |v| v * gain + bias;
    let pure_mix = |a: i32, b: i32| a * 2 + b;

    let mut stack = vec![
        PacketRecord { channel: 1, seq: 10, payload: 100 },
        PacketRecord { channel: 2, seq: 20, payload: 200 },
    ];
    let mut pop_total: i32 = 0;
    while let Some(top) = stack.pop() {
        pop_total += calibrate(top.payload) + top.channel;
    }

    let mut env_nested: Envelope<PacketRecord> = Envelope::wrap(
        7,
        PacketRecord {
            channel: 4,
            seq: 9,
            payload: 55,
        },
    );
    env_nested.tag = 9;

    let mut iter_acc: i32 = 0;
    for k in 0..8 {
        iter_acc += pure_mix(records[k].payload, records[k].seq);
    }

    let status: DecodeStatus<i32> = match eval_batch_step(64, 2, 5) {
        Ok(v) => DecodeStatus::Accepted(v),
        Err(_) => DecodeStatus::Rejected,
    };
    let status_val = match status {
        DecodeStatus::Accepted(x) => x,
        DecodeStatus::Rejected => -1,
    };

    let mut cluster = SensorCluster::zeroed();
    cluster.update_tail(11, 22, 33);
    let cluster_hash = cluster.digest_all();
    let direct_8 = weighted_telemetry_hash(1, 2, 3, 4, 5, 6, 7, 8);

    let mut report = String::from("Telemetry[Rux]");
    report.push(':');
    report.push_str(" OK");
    let mut suffix = String::new();
    suffix.push_str(" (multi-page)");
    report.push_str(&suffix);

    let r_bytes = report.as_bytes();
    println!(
        "{} len={} b0={} b9={}",
        report,
        report.len(),
        r_bytes[0],
        r_bytes[9]
    );
    println!(
        "recs={} r7=({},{}) pop={} env=({},{}) iter={} status={} hash={} h8={}",
        records.len(),
        records[7].channel,
        records[7].payload,
        pop_total,
        env_nested.tag,
        env_nested.inner.payload,
        iter_acc,
        status_val,
        cluster_hash,
        direct_8
    );
}
