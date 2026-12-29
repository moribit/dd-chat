//! Kernel size probe, excludes CLI/OS and model bytes. Host object only.
const r = @import("zinn").recurrent;
export fn zinn_size_probe(data: [*]const u8, len: usize, workspace: [*]i16, output: [*]i32, token: u32) i32 {
    const model = r.Model.open(data[0..len]) catch return -1;
    var ctx = r.Context.init(model, workspace[0 .. model.hidden * 2]) catch return -2;
    ctx.step(token, output[0..model.vocab]) catch return -3;
    return output[0];
}
