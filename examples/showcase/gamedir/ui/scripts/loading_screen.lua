-- Showcase loading screen (RmlUi). The client gamelib drives this module
-- through the fixed API below, called via api.ui.lua_eval from Rust:
--   begin_load(name, file)        -- fill the card for a new load
--   set_progress(fraction, label) -- 0..1 fill + stage label, e.g. "Textures 214 / 405"
--   end_load()                    -- nothing to render; the engine hides the document
--
-- Document visibility is owned by the engine (ui.show / ui.hide), so this
-- module only buffers values and writes them into the DOM. All caller text
-- is escaped before it reaches inner_rml.
LoadingScreen = LoadingScreen or {}
LoadingScreen._document = nil
LoadingScreen._name = ""
LoadingScreen._file = ""
LoadingScreen._progress = 0.0
LoadingScreen._stage = ""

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

local function progress_percent(fraction)
	local f = tonumber(fraction) or 0.0
	if f < 0.0 then
		f = 0.0
	elseif f > 1.0 then
		f = 1.0
	end
	return math.floor(f * 100.0 + 0.5)
end

-- Push the buffered values into the card's elements.
local function apply(document)
	local name = document:GetElementById("load-name")
	local file = document:GetElementById("load-file")
	local fill = document:GetElementById("load-fill")
	local stage = document:GetElementById("load-stage")
	local pct = document:GetElementById("load-pct")
	if name then
		name.inner_rml = escape_rml(LoadingScreen._name)
	end
	if file then
		file.inner_rml = escape_rml(LoadingScreen._file)
	end
	if stage then
		stage.inner_rml = escape_rml(LoadingScreen._stage)
	end
	local percent = progress_percent(LoadingScreen._progress)
	if fill then
		fill.style.width = string.format("%d%%", percent)
	end
	if pct then
		pct.inner_rml = string.format("%d%%", percent)
	end
end

function LoadingScreen.begin_load(name, file)
	LoadingScreen._name = tostring(name or "")
	LoadingScreen._file = tostring(file or "")
	LoadingScreen._progress = 0.0
	LoadingScreen._stage = ""
	if LoadingScreen._document then
		apply(LoadingScreen._document)
	end
end

function LoadingScreen.set_progress(fraction, label)
	LoadingScreen._progress = tonumber(fraction) or 0.0
	LoadingScreen._stage = tostring(label or "")
	if LoadingScreen._document then
		apply(LoadingScreen._document)
	end
end

-- Kept for API symmetry with the engine flow (the engine hides the document
-- itself once the load ends or aborts).
function LoadingScreen.end_load() end

function LoadingScreen.init(document)
	LoadingScreen._document = document
	apply(document)
end

function LoadingScreen.on_show(document)
	LoadingScreen._document = document
	apply(document)
end
