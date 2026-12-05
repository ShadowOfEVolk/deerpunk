-- Showcase test menu (RmlUi). The client gamelib drives this module through
-- the fixed API below, called via api.ui.lua_eval from Rust:
--   set_tests(rows)               -- rows: { { name, file, note? }, … }
--   set_status(text)              -- one-line status under the header ("" clears)
--   set_tod(label, active_token)  -- time-of-day label ("13:00 · day") + preset whose button is active ("" = none)
--
-- Loading progress lives in the loading_screen document
-- (scripts/loading_screen.lua); this menu only carries the list, the status
-- line and the time-of-day widget.
--
-- Each row runs the engine console command `test <name>` (same Lua → console
-- pattern as the ohmyblock main menu). set_tests may arrive before a
-- document exists, so everything is buffered here and re-applied by
-- init/on_show. All caller text is escaped before it reaches inner_rml.
TestMenu = TestMenu or {}
TestMenu._document = nil
TestMenu._rows = nil
TestMenu._status = nil
TestMenu._tod_label = ""
TestMenu._tod_active = ""

-- Preset buttons of the time-of-day block, by element id suffix.
local TOD_PRESET_IDS = { "dawn", "morning", "day", "evening", "sunset", "night" }

local ENTITY_AMP = string.char(38)
local ESCAPES = {
	[ENTITY_AMP] = ENTITY_AMP .. "amp;",
	[string.char(60)] = ENTITY_AMP .. "lt;",
	[string.char(62)] = ENTITY_AMP .. "gt;",
	[string.char(34)] = ENTITY_AMP .. "quot;",
	[string.char(39)] = ENTITY_AMP .. "apos;",
}

-- Escape text for safe embedding into RML text nodes and attribute values.
local function escape_rml(s)
	return (tostring(s):gsub("[&<>\"']", ESCAPES))
end

local function row_rml(t)
	local name = tostring(t.name or "")
	local side = ""
	local note = t.note and tostring(t.note) or ""
	if note ~= "" then
		side = string.format('<span class="test-note">%s</span>', escape_rml(note))
	end
	side = side .. '<span class="test-chevron">›</span>'
	return string.format(
		'<div class="test-row" onclick="cmd(\'test %s\')">'
			.. '<div class="test-main">'
			.. '<div class="test-name">%s</div>'
			.. '<div class="test-file">%s</div>'
			.. '</div>'
			.. '<div class="test-side">%s</div>'
			.. '</div>',
		escape_rml(name),
		escape_rml(name),
		escape_rml(t.file or ""),
		side
	)
end

-- Rebuild the list DOM from the buffered rows.
local function render_list(document)
	local list = document:GetElementById("test-list")
	if not list then
		return
	end
	local rml = {}
	for _, t in ipairs(TestMenu._rows or {}) do
		if tostring(t.name or "") ~= "" then
			rml[#rml + 1] = row_rml(t)
		end
	end
	if #rml == 0 then
		list.inner_rml = '<div class="test-empty">No tests registered</div>'
	else
		list.inner_rml = table.concat(rml)
	end
end

local function apply_status(document)
	local line = document:GetElementById("status")
	if not line then
		return
	end
	if TestMenu._status and TestMenu._status ~= "" then
		line.inner_rml = escape_rml(TestMenu._status)
		line.style.display = "block"
	else
		line.inner_rml = ""
		line.style.display = "none"
	end
end

-- Push the buffered time-of-day label and active preset into the tod block.
local function apply_tod(document)
	local label = document:GetElementById("tod-label")
	if label then
		label.inner_rml = escape_rml(TestMenu._tod_label)
	end
	for _, token in ipairs(TOD_PRESET_IDS) do
		local btn = document:GetElementById("tod-" .. token)
		if btn then
			btn:SetClass("active", token == TestMenu._tod_active)
		end
	end
end

-- Re-apply the whole buffered state to a (possibly fresh) document DOM.
local function apply_state(document)
	render_list(document)
	apply_status(document)
	apply_tod(document)
end

function TestMenu.set_tests(rows)
	TestMenu._rows = rows
	if TestMenu._document then
		render_list(TestMenu._document)
	end
end

function TestMenu.set_status(text)
	TestMenu._status = tostring(text or "")
	if TestMenu._document then
		apply_status(TestMenu._document)
	end
end

function TestMenu.set_tod(label, active_token)
	TestMenu._tod_label = tostring(label or "")
	TestMenu._tod_active = tostring(active_token or "")
	if TestMenu._document then
		apply_tod(TestMenu._document)
	end
end

function TestMenu.init(document)
	TestMenu._document = document
	apply_state(document)
end

function TestMenu.on_show(document)
	TestMenu._document = document
	apply_state(document)
end
