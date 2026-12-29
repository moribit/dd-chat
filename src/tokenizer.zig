const std = @import("std");
pub const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,?!'";
pub const vocab = 7 + chars.len;
pub const pad = 0;
pub const bos = 1;
pub const eos = 2;
pub const unk = 3;
pub const user = 4;
pub const assistant = 5;
pub const turn_end = 6;
/// ASCII case folding and space/tab/CR/LF collapse. Other Unicode scalars become UNK.
pub fn encode(text: []const u8, output: []u8) ![]const u8 {
    const view = try std.unicode.Utf8View.init(text);
    var it = view.iterator();
    var n: usize = 0;
    var pending_space = false;
    while (it.nextCodepoint()) |cp| {
        if (cp == ' ' or cp == '\t' or cp == '\r' or cp == '\n') {
            if (n > 0) pending_space = true;
            continue;
        }
        if (pending_space) {
            if (n >= output.len) return error.InputTooLong;
            output[n] = 7 + 36;
            n += 1;
            pending_space = false;
        }
        if (n >= output.len) return error.InputTooLong;
        const c = if (cp >= 'a' and cp <= 'z') cp - 32 else cp;
        output[n] = if (c <= 127) if (std.mem.indexOfScalar(u8, chars, @intCast(c))) |i| @intCast(i + 7) else unk else unk;
        n += 1;
    }
    return output[0..n];
}
pub fn display(token: usize) ?u8 {
    return if (token >= 7 and token < vocab) chars[token - 7] else null;
}
test "normalization, Unicode, controls, empty and overlength input" {
    var buf: [128]u8 = undefined;
    const a = try encode("  hello\t world! ", &buf);
    var decoded: [128]u8 = undefined;
    for (a, 0..) |id, i| decoded[i] = display(id).?;
    try std.testing.expectEqualStrings("HELLO WORLD!", decoded[0..a.len]);
    try std.testing.expectEqual(@as(usize, 0), (try encode(" \n\t", &buf)).len);
    try std.testing.expectEqualSlices(u8, &.{ unk, unk }, try encode("猫é", &buf));
    for (0..7) |id| try std.testing.expectEqual(@as(?u8, null), display(id));
    const long: [129]u8 = @splat('A');
    try std.testing.expectError(error.InputTooLong, encode(&long, &buf));
    try std.testing.expectError(error.InvalidUtf8, encode(&.{255}, &buf));
}
