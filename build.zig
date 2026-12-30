const std = @import("std");
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const dep = b.dependency("zinn", .{ .target = target, .optimize = optimize });
    const module = b.createModule(.{ .root_source_file = b.path("src/main.zig"), .target = target, .optimize = optimize });
    module.addImport("zinn", dep.module("zinn_infer"));
    const exe = b.addExecutable(.{ .name = "dd-chat", .root_module = module });
    b.installArtifact(exe);
    const trace_module = b.createModule(.{ .root_source_file = b.path("src/trace.zig"), .target = target, .optimize = optimize });
    trace_module.addImport("zinn", dep.module("zinn_infer"));
    const trace = b.addExecutable(.{ .name = "dd-trace", .root_module = trace_module });
    b.installArtifact(trace);
    const evaluator_module = b.createModule(.{ .root_source_file = b.path("src/evaluate.zig"), .target = target, .optimize = optimize });
    evaluator_module.addImport("zinn", dep.module("zinn_infer"));
    b.installArtifact(b.addExecutable(.{ .name = "dd-evaluate", .root_module = evaluator_module }));
    const run = b.addRunArtifact(exe);
    run.addPassthruArgs();
    b.step("run", "Run offline chat").dependOn(&run.step);
    const tests = b.addTest(.{ .root_module = module });
    b.step("test", "Run dd-chat tests").dependOn(&b.addRunArtifact(tests).step);
}
