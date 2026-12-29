const std = @import("std");
const r = @import("zinn").recurrent;
pub fn run(io: std.Io, model: r.Model) !void {
    var ws: [512]i16 = undefined;
    var ctx = try r.Context.init(model, &ws);
    var logits: [256]i32 = undefined;
    var samples: [9]i96 = undefined;
    var checksum: i64 = 0;
    for (&samples) |*ns| {
        ctx.reset();
        const start = std.Io.Clock.awake.now(io);
        for (0..1000) |i| {
            try ctx.step(i % model.vocab, logits[0..model.vocab]);
            checksum +%= logits[i % model.vocab];
        }
        ns.* = start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    }
    std.mem.sort(i96, &samples, {}, std.sort.asc(i96));
    var buf: [1024]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "benchmark host only: 9 x 1000 steps; min/median/max ns_per_token={d}/{d}/{d}; median_tokens_s={d:.1}; checksum={d}; recurrent_macs_per_token={d}; workspace_bytes={d}; lut_bytes={d}\n", .{ @divTrunc(samples[0], 1000), @divTrunc(samples[4], 1000), @divTrunc(samples[8], 1000), 1e12 / @as(f64, @floatFromInt(samples[4])), checksum, 3 * model.hidden * model.hidden + model.vocab * model.hidden, model.workspaceSize(), @sizeOf(@TypeOf(r.lut.tanh_q15)) });
    try std.Io.File.stdout().writeStreamingAll(io, text);
}
