import assert from "node:assert/strict";

class FakeNode {
  constructor(tagName = "", text = "") {
    this.tagName = tagName.toUpperCase();
    this.nodeType = tagName ? 1 : 3;
    this.attributes = {};
    this.childNodes = [];
    this._text = text;
    this.className = "";
  }

  append(...children) {
    this.childNodes.push(...children);
  }

  setAttribute(name, value) {
    this.attributes[name] = String(value);
  }

  get firstChild() {
    return this.childNodes[0] || null;
  }

  get textContent() {
    return this.nodeType === 3 ? this._text : this._text + this.childNodes.map((child) => child.textContent).join("");
  }

  set textContent(value) {
    this._text = String(value);
    this.childNodes = [];
  }
}

globalThis.document = {
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => new FakeNode("", String(text)),
  querySelector: () => null,
};
globalThis.window = { location: { origin: "http://127.0.0.1:8099" } };

const { renderMarkdown } = await import("../src/api/static/shared.js");

const rendered = renderMarkdown(`## Install **vLLM**

- **Standard:** use \`pip install vllm\`.
- [Documentation](https://docs.vllm.ai/)

1. Create an environment
2. Install the package

\`\`\`bash
export PYTHON_VERSION=39
pip install vllm-\${PYTHON_VERSION}.whl
\`\`\``);

const descendants = (root, tag) => {
  const matches = [];
  const visit = (item) => {
    if (item.tagName === tag.toUpperCase()) matches.push(item);
    item.childNodes.forEach(visit);
  };
  visit(root);
  return matches;
};

assert.equal(rendered.textContent.includes("**"), false);
assert.equal(rendered.textContent.includes("`pip install vllm`"), false);
assert.equal(descendants(rendered, "strong").length, 2);
assert.equal(descendants(rendered, "ol").length, 1);
assert.equal(descendants(rendered, "a")[0].attributes.href, "https://docs.vllm.ai/");
assert.equal(descendants(rendered, "pre")[0].textContent, "export PYTHON_VERSION=39\npip install vllm-${PYTHON_VERSION}.whl\n");

const unsafe = renderMarkdown("[unsafe](javascript:alert(1))");
assert.equal(descendants(unsafe, "a").length, 0);
