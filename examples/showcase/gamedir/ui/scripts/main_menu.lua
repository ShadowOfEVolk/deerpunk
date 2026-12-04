-- Showcase test menu (RmlUi). The client gamelib drives this module through
-- the fixed API below, called via api.ui.lua_eval from Rust:
--   set_tests(rows)               -- rows: { { name, file, note? }, … }
--   begin_load(name, file)        -- swap the list for the loading panel
--   set_progress(fraction, label) -- 0..1 fill + stage label, e.g. "Textures 214 / 405"
--   end_load(ok, error_text)      -- back to the list; error_text goes to the status line on failure
--   set_status(text)              -- one-line status under the header ("" clears)
--   set_tod(label, active_token)  -- time-of-day label ("13:00 · day") + preset whose button is active ("" = none)
--
-- Each row runs the engine console command `test <name>` (same Lua → console
-- pattern as the ohmyblock main menu). set_tests may arrive before a document
-- exists or while loading, so everything is buffered here and re-applied by
-- init/on_show; while loading the list is hidden and the buffer simply waits
-- until end_load. All caller text is escaped before it reaches inner_rml.
TestMenu = TestMenu or {}
TestMenu._document = nil
TestMenu._rows = nil
TestMenu._loading = false
TestMenu._load_name = ""
TestMenu._load_file = ""
TestMenu._progress = 0.0
TestMenu._stage = ""
TestMenu._status = nil
TestMenu._tod_label = ""
TestMenu._tod_active = ""

-- Preset buttons of the time-of-day block, by element id suffix.
local TOD_PRESET_IDS = { "dawn", "morning", "day", "evening", "sunset", "night" }

-- Escape text for safe embedding into RML text nodes and attribute values.
local function escape_rml(s)
	return (tostring(s)
		:gsub("&", "&amp;")
		:gsub("<", "&lt;")
		:gsub(">", "&gt;")
		:gsub('"', "&quot;")
		:gsub("'", "&apos;"))
end

local function progress_percent(fraction)
	local f = tonumber(fraction) or 0.0
	if f < 0.0 then
		f = 0.0
	elseif f > 1.0 then
		f = 1.0
	end
	return math.floor(f * 100.0 + 0.5)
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

-- Rebuild the list DOM from the buffered rows (list state only).
local function render_list(document)
	if TestMenu._loading then
		return
	end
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

-- Push the buffered loading values into the loading panel's elements.
local function apply_load(document)
	local name = document:GetElementById("load-name")
	local file = document:GetElementById("load-file")
	local fill = document:GetElementById("load-fill")
	local stage = document:GetElementById("load-stage")
	local pct = document:GetElementById("load-pct")
	if name then
		name.inner_rml = escape_rml(TestMenu._load_name)
	end
	if file then
		file.inner_rml = escape_rml(TestMenu._load_file)
	end
	if stage then
		stage.inner_rml = escape_rml(TestMenu._stage)
	end
	local percent = progress_percent(TestMenu._progress)
	if fill then
		fill.style.width = string.format("%d%%", percent)
	end
	if pct then
		pct.inner_rml = string.format("%d%%", percent)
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
	local list = document:GetElementById("test-list")
	local loading = document:GetElementById("loading")
	if TestMenu._loading then
		if list then
			list.style.display = "none"
		end
		if loading then
			loading.style.display = "block"
		end
		apply_load(document)
	else
		if list then
			list.style.display = "block"
		end
		if loading then
			loading.style.display = "none"
		end
		render_list(document)
	end
	apply_status(document)
	apply_tod(document)
end

function TestMenu.set_tests(rows)
	TestMenu._rows = rows
	if TestMenu._document and not TestMenu._loading then
		render_list(TestMenu._document)
	end
end

function TestMenu.begin_load(name, file)
	TestMenu._loading = true
	TestMenu._load_name = tostring(name or "")
	TestMenu._load_file = tostring(file or "")
	TestMenu._progress = 0.0
	TestMenu._stage = ""
	if not TestMenu._document then
		return
	end
	local list = TestMenu._document:GetElementById("test-list")
	local loading = TestMenu._document:GetElementById("loading")
	if list then
		list.style.display = "none"
	end
	if loading then
		loading.style.display = "block"
	end
	apply_load(TestMenu._document)
end

function TestMenu.set_progress(fraction, label)
	TestMenu._progress = tonumber(fraction) or 0.0
	TestMenu._stage = tostring(label or "")
	if TestMenu._document then
		apply_load(TestMenu._document)
	end
end

function TestMenu.end_load(ok, error_text)
	TestMenu._loading = false
	if TestMenu._document then
		local list = TestMenu._document:GetElementById("test-list")
		local loading = TestMenu._document:GetElementById("loading")
		if list then
			list.style.display = "block"
		end
		if loading then
			loading.style.display = "none"
		end
		-- Pick up rows buffered by set_tests while the panel was loading.
		render_list(TestMenu._document)
	end
	-- A failed load surfaces the error; a success clears a stale one.
	if ok then
		TestMenu.set_status("")
	else
		TestMenu.set_status(error_text)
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
