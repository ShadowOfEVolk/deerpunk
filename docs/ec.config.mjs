/**
 * deerpunk Expressive Code themes. Starlight wires two themes to its own `data-theme`
 * attribute (`dark` → frozen night, `light` → snowfield); both keep code blocks dark so
 * syntax colors never flip under the reader. All colors come from the token palette in
 * src/styles/tokens.css; the code background is the deep steel surface and text is frost.
 */
const deepSteel = {
	// Frozen night: the site's dark surface, a step above the page background.
	name: 'deerpunk-night',
	type: 'dark',
	colors: {
		'editor.background': '#111922',
		'editor.foreground': '#dce8f0',
	},
	tokenColors: [
		// Slate comments: one step brighter than --dp-steel so they stay above 4.5:1 on the
		// deep steel background.
		{ scope: ['comment', 'punctuation.definition.comment'], settings: { foreground: '#7e919e', fontStyle: 'italic' } },
		// Rust keywords and markup tags.
		{
			scope: ['keyword', 'keyword.operator.logical', 'storage.type', 'storage.modifier', 'entity.name.tag'],
			settings: { foreground: '#ff9463' },
		},
		// Antler bone strings and characters.
		{ scope: ['string', 'string.quoted', 'constant.other.symbol', 'meta.string'], settings: { foreground: '#e2d6bf' } },
		// Ice functions, classes and attributes: the "hot" identifiers glow cold.
		{
			scope: [
				'entity.name.function',
				'support.function',
				'meta.function-call',
				'entity.name.type',
				'entity.name.class',
				'support.type',
				'support.class',
				'entity.other.attribute-name',
			],
			settings: { foreground: '#7fdcef' },
		},
		// Amber numbers and language constants.
		{ scope: ['constant.numeric', 'constant.language', 'constant.character.escape'], settings: { foreground: '#f0b24a' } },
		// Markup headings take the rust accent in bold.
		{ scope: ['markup.heading'], settings: { foreground: '#ff9463', fontStyle: 'bold' } },
		{ scope: ['markup.bold'], settings: { fontStyle: 'bold' } },
		{ scope: ['markup.italic'], settings: { fontStyle: 'italic' } },
	],
};

// Snowfield: identical syntax palette on a steel background one step lighter, so the block
// keeps its dark terminal feel when the page around it is light.
const snowSteel = {
	name: 'deerpunk-snow',
	type: 'light',
	colors: {
		'editor.background': '#141f2b',
		'editor.foreground': '#dce8f0',
	},
	tokenColors: deepSteel.tokenColors,
};

export default {
	themes: [deepSteel, snowSteel],
		styleOverrides: {
		// The frame keeps Starlight's square corners; the border follows the token palette.
		borderColor: 'var(--dp-border-strong)',
		// No drop shadow: flat, stamped panels.
		frameBoxShadowCssValue: 'none',
	},
};
