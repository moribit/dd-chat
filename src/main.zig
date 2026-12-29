const std = @import("std");
const r = @import("zinn").recurrent;
const t = @import("tokenizer.zig");
const s = @import("sampler.zig");
const c = @import("chat.zig");
fn put(io: std.Io, text: []const u8) !void {
    try std.Io.File.stdout().writeStreamingAll(io, text);
}
fn report(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [1024]u8 = undefined;
    try put(io, try std.fmt.bufPrint(&buf, fmt, args));
}
fn now(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).nanoseconds;
}
fn generate(io: std.Io, chat: *c.Chat, prompt: []const u8, options: s.Options, max_len: usize) !void {
    const start = now(io);
    try chat.begin(prompt);
    const processed = now(io);
    var ids: [1024]u8 = undefined;
    var n: usize = 0;
    var ended = false;
    var first: i96 = processed;
    while (n < max_len) {
        const id = try chat.next(options, ids[0..n]);
        if (n == 0) first = now(io);
        if (id == null) {
            ended = true;
            break;
        }
        ids[n] = id.?;
        n += 1;
        const byte = [_]u8{t.display(id.?).?};
        try put(io, &byte);
        if (c.repeated(ids[0..n])) break;
    }
    if (!ended) try chat.finish();
    const end = now(io);
    try report(io, "\n[chars={d} input_ms={d:.3} first_token_ms={d:.3} output_char_s={d:.1} stop={s}]\n", .{ n, @as(f64, @floatFromInt(processed - start)) / 1e6, @as(f64, @floatFromInt(first - start)) / 1e6, @as(f64, @floatFromInt(n)) * 1e9 / @as(f64, @floatFromInt(@max(1, end - processed))), if (ended) "model" else if (n == max_len) "length" else "repeat" });
}
pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    const io = init.io;
    var path: []const u8 = "models/gru64.zinn";
    var prompt: ?[]const u8 = null;
    var bench = false;
    var info = false;
    var options: s.Options = .{};
    var seed: u64 = 42;
    var max_len: usize = 64;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const key = args[i];
        if (std.mem.eql(u8, key, "--help")) {
            try put(io, "dd-chat: --model FILE --prompt TEXT --temperature 0..10 --top-k N --top-p 0..1 --repetition-penalty 1..10 --max-length 1..1024 --seed N --info --benchmark\nInteractive: /reset /quit. Ctrl-C interrupts the process.\n");
            return;
        }
        if (std.mem.eql(u8, key, "--benchmark")) {
            bench = true;
            continue;
        }
        if (std.mem.eql(u8, key, "--info")) {
            info = true;
            continue;
        }
        if (i + 1 >= args.len) return error.MissingOptionValue;
        i += 1;
        const value = args[i];
        if (std.mem.eql(u8, key, "--model")) path = value else if (std.mem.eql(u8, key, "--prompt")) prompt = value else if (std.mem.eql(u8, key, "--temperature")) options.temperature = try std.fmt.parseFloat(f64, value) else if (std.mem.eql(u8, key, "--top-p")) options.top_p = try std.fmt.parseFloat(f64, value) else if (std.mem.eql(u8, key, "--repetition-penalty")) options.repetition_penalty = try std.fmt.parseFloat(f64, value) else if (std.mem.eql(u8, key, "--top-k")) options.top_k = try std.fmt.parseInt(usize, value, 10) else if (std.mem.eql(u8, key, "--max-length")) max_len = try std.fmt.parseInt(usize, value, 10) else if (std.mem.eql(u8, key, "--seed")) seed = try std.fmt.parseInt(u64, value, 10) else return error.UnknownOption;
    }
    if (!std.math.isFinite(options.temperature) or options.temperature < 0 or options.temperature > 10 or (options.temperature > 0 and options.temperature < 0.01) or
        !std.math.isFinite(options.top_p) or options.top_p <= 0 or options.top_p > 1 or !std.math.isFinite(options.repetition_penalty) or options.repetition_penalty < 1 or options.repetition_penalty > 10 or max_len == 0 or max_len > 1024) return error.InvalidOption;
    const load_start = now(io);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(512 * 1024));
    const model = try r.Model.open(bytes);
    const loaded = now(io);
    var workspace: [512]i16 = undefined;
    var chat = try c.Chat.init(model, &workspace, seed);
    const initialized = now(io);
    try report(io, "dd-chat\ndot dash chat\n\nModel: GRU{d} INT8 ({d} bytes)\nBackend: Zinn\nMode: Offline\nWorkspace: {d} bytes, state: {d} bytes (included)\nLoad+validate_ms: {d:.3} Init+BOS_ms: {d:.3}\n", .{ model.hidden, bytes.len, model.workspaceSize(), model.hidden * 2, @as(f64, @floatFromInt(loaded - load_start)) / 1e6, @as(f64, @floatFromInt(initialized - loaded)) / 1e6 });
    if (info) try report(io, "RAM layout: model_handle={d} chat_handle={d} reserved_workspace={d}; tokenizer_chars={d} sampler_exp_lut={d} bytes\n", .{ @sizeOf(r.Model), @sizeOf(c.Chat), @sizeOf(@TypeOf(workspace)), t.chars.len, @sizeOf(@TypeOf(r.lut.exp_neg_q15)) });
    if (bench) {
        try @import("benchmark.zig").run(io, model);
        return;
    }
    if (info) return;
    if (prompt) |p| {
        try generate(io, &chat, p, options, max_len);
        return;
    }
    var line: [4096]u8 = undefined;
    while (true) {
        try put(io, "> ");
        var n: usize = 0;
        var eof = false;
        var overflow = false;
        while (true) {
            var byte: [1]u8 = undefined;
            const got = try std.Io.File.stdin().readStreaming(io, &.{&byte});
            if (got == 0) {
                eof = true;
                break;
            }
            if (byte[0] == '\n') break;
            if (n < line.len) {
                line[n] = byte[0];
                n += 1;
            } else overflow = true;
        }
        if (eof and n == 0) break;
        if (overflow) {
            try put(io, "InputTooLong\n");
            continue;
        }
        const text = std.mem.trim(u8, line[0..n], " \r\t");
        if (std.mem.eql(u8, text, "/quit")) break;
        if (std.mem.eql(u8, text, "/reset")) {
            try chat.reset();
            try put(io, "Conversation reset.\n");
            continue;
        }
        generate(io, &chat, text, options, max_len) catch |err| {
            try report(io, "Input error: {s}\n", .{@errorName(err)});
        };
        if (eof) break;
    }
}
test {
    _ = t;
    _ = s;
    _ = c;
    _ = @import("integration_tests.zig");
}
