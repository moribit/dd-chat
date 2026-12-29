const t = @import("tokenizer.zig");
const r = @import("zinn").recurrent;
const s = @import("sampler.zig");
pub const Chat = struct {
    ctx: r.Context,
    sampler: s.Sampler,
    logits: [t.vocab]i32 = undefined,
    turns: usize = 0,
    pub fn init(model: r.Model, workspace: []i16, seed: u64) !Chat {
        if (model.vocab != t.vocab) return error.VocabularyMismatch;
        var chat: Chat = .{ .ctx = try r.Context.init(model, workspace), .sampler = s.Sampler.init(seed) };
        try chat.reset();
        return chat;
    }
    pub fn reset(self: *Chat) !void {
        self.ctx.reset();
        self.turns = 0;
        try self.ctx.step(t.bos, &self.logits);
    }
    pub fn begin(self: *Chat, input: []const u8) !void {
        var buf: [128]u8 = undefined;
        const ids = try t.encode(input, &buf);
        if (ids.len == 0) return error.EmptyInput;
        // Deterministic finite session; bound recurrent history without a heap buffer.
        if (self.turns >= 8) try self.reset();
        try self.ctx.step(t.user, &self.logits);
        for (ids) |id| try self.ctx.step(id, &self.logits);
        try self.ctx.step(t.turn_end, &self.logits);
        try self.ctx.step(t.assistant, &self.logits);
        self.turns += 1;
    }
    pub fn next(self: *Chat, options: s.Options, recent: []const u8) !?u8 {
        const id = self.sampler.sample(&self.logits, options, recent);
        if (id == t.eos or id == t.turn_end) {
            try self.ctx.step(t.turn_end, &self.logits);
            return null;
        }
        try self.ctx.step(id, &self.logits);
        return @intCast(id);
    }
    pub fn finish(self: *Chat) !void {
        try self.ctx.step(t.turn_end, &self.logits);
    }
};
/// Detect an identical 4-character block repeated three times.
pub fn repeated(ids: []const u8) bool {
    if (ids.len < 12) return false;
    const n = ids.len;
    return @import("std").mem.eql(u8, ids[n - 4 ..], ids[n - 8 .. n - 4]) and @import("std").mem.eql(u8, ids[n - 4 ..], ids[n - 12 .. n - 8]);
}
