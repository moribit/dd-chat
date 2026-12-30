//! Offline integer-generation evaluation using the existing Zinn recurrent engine.
const std = @import("std");
const r = @import("zinn").recurrent;
const t = @import("tokenizer.zig");
const s = @import("sampler.zig");
const Case = struct { id: []const u8, prefix: []const u8 };
const Suite = struct { cases: []const Case };
pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.ExpectedModelAndTokenizedSuite;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], a, .limited(512 * 1024));
    const model = try r.Model.open(bytes);
    if (model.vocab != t.vocab) return error.VocabularyMismatch;
    const input = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], a, .limited(4 * 1024 * 1024));
    const suite = (try std.json.parseFromSlice(Suite, a, input, .{})).value;
    for (suite.cases) |item| {
        if (item.prefix.len == 0) return error.EmptyPrefix;
        var workspace: [512]i16 = undefined;
        var context = try r.Context.init(model, &workspace);
        var logits: [t.vocab]i32 = undefined;
        for (item.prefix) |token| try context.step(token, &logits);
        var sampler = s.Sampler.init(42);
        var recent: [64]u8 = undefined;
        var output: [64]u8 = undefined;
        var n: usize = 0;
        var stop: []const u8 = "length";
        while (n < output.len) {
            const token = sampler.sample(&logits, .{ .temperature = 0 }, recent[0..n]);
            if (token == t.eos or token == t.turn_end) {
                stop = "model";
                break;
            }
            recent[n] = @intCast(token);
            output[n] = t.display(token).?;
            n += 1;
            try context.step(token, &logits);
        }
        const json = try std.json.Stringify.valueAlloc(a, .{ .id = item.id, .reply = output[0..n], .stop = stop }, .{});
        try std.Io.File.stdout().writeStreamingAll(init.io, json);
        try std.Io.File.stdout().writeStreamingAll(init.io, "\n");
    }
}
