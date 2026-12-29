const std = @import("std");
const t = @import("tokenizer.zig");
const r = @import("zinn").recurrent;
pub const Options = struct { temperature: f64 = 0.8, top_k: usize = 8, top_p: f64 = 1.0, repetition_penalty: f64 = 1.0 };
pub const Sampler = struct {
    state: u64,
    pub fn init(seed: u64) Sampler {
        return .{ .state = if (seed == 0) 0x9e3779b97f4a7c15 else seed };
    }
    pub fn random(self: *Sampler) u32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        return @truncate(self.state >> 16);
    }
    /// Integer LUT approximation to exp(-distance/temp), no floating point in draw loop.
    /// Options are converted once per draw; MCU C API uses preconverted Q12 temperature.
    pub fn sample(self: *Sampler, logits: []const i32, options: Options, recent: []const u8) usize {
        var ids: [t.vocab]usize = undefined;
        var scores: [t.vocab]i64 = undefined;
        var n: usize = 0;
        for (logits, 0..) |value, i| {
            if (i < 7 and i != t.eos and i != t.turn_end) continue;
            var v: i64 = value;
            if (std.mem.indexOfScalar(u8, recent, @intCast(i)) != null and options.repetition_penalty > 1) {
                const penalty: i64 = @intFromFloat(options.repetition_penalty * 4096);
                v = if (v >= 0) @divTrunc(v * 4096, penalty) else @divTrunc(v * penalty, 4096);
            }
            var j = n;
            while (j > 0 and v > scores[j - 1]) : (j -= 1) {
                ids[j] = ids[j - 1];
                scores[j] = scores[j - 1];
            }
            ids[j] = i;
            scores[j] = v;
            n += 1;
        }
        if (options.temperature == 0) return ids[0];
        if (options.top_k > 0) n = @min(n, options.top_k);
        const temperature: i64 = @intFromFloat(options.temperature * 4096);
        var weights: [t.vocab]u64 = undefined;
        var sum: u64 = 0;
        for (0..n) |i| {
            const d = @divTrunc((scores[0] - scores[i]) * 4096, temperature);
            // exp(-d/temperature), LUT step 1/64, tails at >=8 excluded.
            weights[i] = if (d >= 32768) 0 else r.lut.exp_neg_q15[@intCast(@divTrunc(d, 64))];
            sum += weights[i];
        }
        if (options.top_p < 1) {
            const cutoff: u64 = @intFromFloat(@as(f64, @floatFromInt(sum)) * options.top_p);
            var cumulative: u64 = 0;
            for (0..n) |i| {
                cumulative += weights[i];
                if (cumulative >= cutoff) {
                    n = i + 1;
                    sum = cumulative;
                    break;
                }
            }
        }
        var draw = (@as(u64, self.random()) * sum) >> 32;
        for (0..n) |i| {
            if (draw < weights[i]) return ids[i];
            draw -= weights[i];
        }
        return ids[0];
    }
};
test "seed reproducibility, greedy, top-k and control masking" {
    var a = Sampler.init(42);
    var b = Sampler.init(42);
    const logits: [t.vocab]i32 = @splat(0);
    for (0..100) |_| {
        const x = a.sample(&logits, .{}, &.{});
        try std.testing.expectEqual(x, b.sample(&logits, .{}, &.{}));
        try std.testing.expect(x == t.eos or x == t.turn_end or x >= 7);
    }
    try std.testing.expectEqual(@as(usize, t.eos), a.sample(&logits, .{ .temperature = 0 }, &.{}));
    try std.testing.expectEqual(@as(usize, t.eos), a.sample(&logits, .{ .top_k = 1 }, &.{}));
}

test "top-p nucleus and sign-aware repetition penalty" {
    var sampler = Sampler.init(1);
    var logits: [t.vocab]i32 = @splat(-10000);
    logits[7] = 4096;
    logits[8] = 3072;
    try std.testing.expectEqual(@as(usize, 7), sampler.sample(&logits, .{ .top_p = 0.0001 }, &.{}));
    try std.testing.expectEqual(@as(usize, 8), sampler.sample(&logits, .{ .temperature = 0, .repetition_penalty = 2 }, &.{7}));
    logits[7] = -1024;
    logits[8] = -1536;
    try std.testing.expectEqual(@as(usize, 8), sampler.sample(&logits, .{ .temperature = 0, .repetition_penalty = 2 }, &.{7}));
}
