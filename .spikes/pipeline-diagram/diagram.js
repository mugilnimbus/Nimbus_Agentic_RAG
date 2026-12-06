// Spike 12: draw one saved recipe as a read-only Cytoscape.js pipeline in the fixed stage order.
// Loaded into the dashboard page after cytoscape.min.js. Exposes window.spikeDiagram(recipe, container).
(function () {
  const STORE = ["vector", "graph", "sql"];
  const modelOf = (entry) => (entry && entry.model ? `${entry.model.connection}/${entry.model.model}` : "");

  function steps(recipe) {
    const s = recipe.stages;
    const nodes = []; const edges = []; let column = 0;
    const add = (id, stage, option, row = 0, extra = {}) => {
      nodes.push({ data: { id, label: [stage, option, extra.model || ""].filter(Boolean).join("\n"), stage, option, model: extra.model || "", off: option === "none" ? 1 : 0, uses: extra.model ? 1 : 0 },
                   position: { x: column * 170, y: row * 90 } });
      return id;
    };
    const link = (from, to) => edges.push({ data: { id: `${from}-${to}`, source: from, target: to } });
    const chainColumn = (ids) => { column += 1; return ids; };
    if (recipe.kind === "ingestion") {
      let last = add("source", "Source", "file");
      for (const [id, name] of [["extraction", "Extraction"], ["cleaning", "Cleaning"], ["chunking", "Chunking"]]) {
        column += 1; const node = add(id, name, s[id].option, 0, { model: modelOf(s[id]) }); link(last, node); last = node;
      }
      column += 1;
      const enrich = ["summary", "keywords", "questions"].map((id, row) => add(id, id[0].toUpperCase() + id.slice(1), s[id].option, row - 1, { model: modelOf(s[id]) }));
      enrich.forEach((id) => link(last, id));
      column += 1; const compose = add("embedded_text", "Embedded text", s.embedded_text.option); enrich.forEach((id) => link(id, compose));
      column += 1; const embed = add("embedding", "Embedding", "model", 0, { model: modelOf(s.embedding) }); link(compose, embed);
      column += 1;
      s.stores.databases.forEach((db, row) => link(embed, add(`store_${db}`, "Store", db, row - (s.stores.databases.length - 1) / 2)));
    } else {
      let last = add("question", "Question", s.policy.option.replace("_", " "));
      column += 1; const mode = add("mode", "Agent mode", s.mode.option); link(last, mode); last = mode;
      column += 1; const transform = add("transform", "Transform", s.transform.option, 0, { model: modelOf(s.transform) }); link(last, transform);
      column += 1;
      const branches = [...s.search.databases.filter((db) => STORE.includes(db)), ...(s.search.bm25 ? ["bm25"] : [])];
      const branchIds = branches.map((db, row) => add(`search_${db}`, `Search ${db}`, db === "bm25" ? "lexical" : s.search.scope, row - (branches.length - 1) / 2));
      branchIds.forEach((id) => link(transform, id));
      column += 1; const fusion = add("fusion", "Fusion", s.fusion.option); branchIds.forEach((id) => link(id, fusion)); last = fusion;
      column += 1; const expand = add("graph_expansion", "Graph expansion", s.graph_expansion.option); link(last, expand); last = expand;
      s.rerankers.forEach((entry, index) => { column += 1; const id = add(`rerank_${index}`, `Rerank ${index + 1}`, entry.option, 0, { model: modelOf(entry) }); link(last, id); last = id; });
      column += 1; const cutoff = add("cutoff", "Cutoff", s.cutoff.min_score ? `≥ ${s.cutoff.min_score} of top` : "off"); link(last, cutoff); last = cutoff;
      column += 1; const context = add("context", "Context", `top ${s.context.top_k} · ${s.context.expansion}`); link(last, context); last = context;
      column += 1; const answer = add("answer", "Answer", s.answer.option === "model" ? "model" : "none", 0, { model: modelOf(s.answer) }); link(last, answer);
      chainColumn([]);
    }
    return [...nodes, ...edges];
  }

  window.spikeDiagram = function (recipe, container) {
    const events = [];
    const cy = cytoscape({
      container, elements: steps(recipe), layout: { name: "preset", fit: true, padding: 24 },
      autoungrabify: true, boxSelectionEnabled: false, userZoomingEnabled: true, userPanningEnabled: true,
      style: [
        { selector: "node", style: { shape: "round-rectangle", width: 140, height: 62, "background-color": "#100d19", "border-width": 1, "border-color": "#2b2040",
          label: "data(label)", color: "#f7f3ff", "font-size": 10, "text-wrap": "wrap", "text-max-width": 130, "text-valign": "center", "font-family": "Inter, system-ui, sans-serif" } },
        { selector: "node[uses = 1]", style: { "border-color": "#a855f7", "border-width": 2 } },
        { selector: "node[off = 1]", style: { opacity: 0.45 } },
        { selector: "node:selected", style: { "border-color": "#39f0a5", "border-width": 3 } },
        { selector: "edge", style: { width: 1.5, "line-color": "#6640a0", "target-arrow-color": "#6640a0", "target-arrow-shape": "triangle", "curve-style": "bezier" } },
      ],
    });
    cy.on("tap", "node", (event) => events.push({ type: "tap", ...event.target.data() }));
    cy.on("mouseover", "node", (event) => { container.title = event.target.data("label").replaceAll("\n", " · "); events.push({ type: "hover", id: event.target.id() }); });
    return { cy, events };
  };
})();
