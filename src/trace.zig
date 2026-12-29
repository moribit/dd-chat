//! Deterministic binary numerical trace tool; no generation/sampling.
const std = @import("std");
const r = @import("zinn").recurrent;
pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 2) return error.ExpectedModel;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], a, .limited(512 * 1024));
    const model = try r.Model.open(bytes);
    var ws: [512]i16 = undefined;
    var ctx = try r.Context.init(model, &ws);
    var logits: [256]i32 = undefined;
    var out: [1536]u8 = undefined;
    for (0..64) |i| {
        try ctx.step((i * 17 + 3) % model.vocab, logits[0..model.vocab]);
        for (logits[0..model.vocab], 0..) |v, j| std.mem.writeInt(i32, out[j * 4 ..][0..4], v, .little);
        try ctx.save(out[model.vocab * 4 ..][0 .. model.hidden * 2]);
        try std.Io.File.stdout().writeStreamingAll(init.io, out[0 .. model.vocab * 4 + model.hidden * 2]);
    }
}
