//! Mistral v15 token-level reply parser: [THINK]/[/THINK] reasoning and [TOOL_CALLS]name[ARGS]{...} calls.
const std = @import("std");
const json = @import("json");
const mt = @import("model_text.zig");
const specs = @import("tool_specs.zig");
const V = json.Value;
const A = std.mem.Allocator;

pub const Result = struct {
    content: []const u8,
    reasoning: []const u8,
    calls: ?[]V,
    reasoning_tokens: usize,
};

const Markers = struct {
    think_open: ?u32,
    think_close: ?u32,
    tool_calls: ?u32,
    args: ?u32,
    call_id: ?u32,

    fn from(text: mt.Text) Markers {
        return .{
            .think_open = text.tokenId("[THINK]"),
            .think_close = text.tokenId("[/THINK]"),
            .tool_calls = text.tokenId("[TOOL_CALLS]"),
            .args = text.tokenId("[ARGS]"),
            .call_id = text.tokenId("[CALL_ID]"),
        };
    }
};

fn isId(tok: u32, target: ?u32) bool {
    return if (target) |t| tok == t else false;
}

fn knownTools(a: A, offered: []const V) A.Error!std.StringArrayHashMapUnmanaged([]const u8) {
    var map: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
    for (offered) |tool| {
        const name = try specs.toolName(a, tool);
        try map.put(a, try std.ascii.allocLowerString(a, name), name);
    }
    return map;
}

fn buildCall(a: A, name: []const u8, raw_args: []const u8, custom_id: ?[]const u8, index: usize) A.Error!V {
    const fn_obj = try json.newObject(a);
    try fn_obj.put(a, "name", .{ .string = name });
    try fn_obj.put(a, "arguments", .{ .string = raw_args });
    const call = try json.newObject(a);
    const id_str = if (custom_id) |cid| (if (cid.len > 0) cid else try std.fmt.allocPrint(a, "call_{d}", .{index + 1})) else try std.fmt.allocPrint(a, "call_{d}", .{index + 1});
    try call.put(a, "id", .{ .string = id_str });
    try call.put(a, "type", .{ .string = "function" });
    try call.put(a, "function", .{ .object = fn_obj });
    return .{ .object = call };
}

pub fn parse(a: A, text: mt.Text, tokens: []const u32, thinking: bool, offered: []const V, finished: bool) A.Error!Result {
    const m = Markers.from(text);
    var reasoning_ids: std.ArrayList(u32) = .empty;
    var content_ids: std.ArrayList(u32) = .empty;
    var calls: std.ArrayList(V) = .empty;

    var in_think = false;
    var i: usize = 0;

    // Leading [THINK]...[/THINK] block when thinking is active.
    if (thinking and i < tokens.len and isId(tokens[i], m.think_open)) {
        in_think = true;
        i += 1;
        while (i < tokens.len) : (i += 1) {
            if (isId(tokens[i], m.think_close)) {
                in_think = false;
                i += 1;
                break;
            }
            try reasoning_ids.append(a, tokens[i]);
        }
    }

    // Remaining tokens: prose until [TOOL_CALLS] (if tools are offered), then tool calls.
    var known = if (offered.len > 0) try knownTools(a, offered) else std.StringArrayHashMapUnmanaged([]const u8).empty;
    while (i < tokens.len) {
        if (offered.len > 0 and isId(tokens[i], m.tool_calls)) {
            if (!finished) break; // Hold tool call tokens back during streaming until finalized.
            i += 1;
            const name_start = i;
            var name_end = i;
            var cid_start: ?usize = null;
            var cid_end: ?usize = null;
            while (i < tokens.len and !isId(tokens[i], m.args) and !isId(tokens[i], m.tool_calls)) : (i += 1) {
                if (isId(tokens[i], m.call_id) and cid_start == null) {
                    name_end = i;
                    cid_start = i + 1;
                }
            }
            if (cid_start == null) name_end = i else cid_end = i;
            if (i < tokens.len and isId(tokens[i], m.args)) {
                i += 1;
                const args_start = i;
                while (i < tokens.len and !isId(tokens[i], m.tool_calls)) : (i += 1) {}
                const raw_name = std.mem.trim(u8, try text.decode(a, tokens[name_start..name_end]), " \t\r\n");
                const lower = try std.ascii.allocLowerString(a, raw_name);
                const raw_args = std.mem.trim(u8, try text.decode(a, tokens[args_start..i]), " \t\r\n");
                const cid = if (cid_start != null and cid_end != null)
                    std.mem.trim(u8, try text.decode(a, tokens[cid_start.?..cid_end.?]), " \t\r\n")
                else
                    null;
                if (known.get(lower)) |canonical| {
                    const parsed_args = try json.parse(a, raw_args);
                    if (parsed_args == .ok and parsed_args.ok == .object) {
                        try calls.append(a, try buildCall(a, canonical, raw_args, cid, calls.items.len));
                        continue;
                    }
                }
            }
            // Malformed or unoffered tool call: keep raw tokens out of calls.
            continue;
        }
        try content_ids.append(a, tokens[i]);
        i += 1;
    }

    const reasoning = if (reasoning_ids.items.len > 0) try text.decode(a, reasoning_ids.items) else "";
    const content = if (content_ids.items.len > 0) try text.decode(a, content_ids.items) else "";
    return .{
        .content = content,
        .reasoning = reasoning,
        .calls = if (calls.items.len > 0) calls.items else null,
        .reasoning_tokens = reasoning_ids.items.len,
    };
}
