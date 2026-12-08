const explorerNav = document.createElement('button');
const explorer_examples = {
  astronomy: 'We study the properties of rare astronomical objects using observations from',
  biology: 'Protein folding depends on interactions between amino acids and the surrounding',
  physics: 'The quantum state of a system evolves according to the',
  language: 'Scientific language models are trained on research abstracts to predict the next',
  math: 'We investigate the structure of a graph by measuring the connectivity between'
};
document.getElementById('explorer_load_example').addEventListener('click', () => {
  document.getElementById('explorer_text').value = explorer_examples[document.getElementById('explorer_example').value];
});
const generation_example = document.createElement('select');
generation_example.setAttribute('aria-label', 'Generation example prompt');
const generationExamples = {
  'Choose an example prompt': '',
  'Rare astronomical objects': explorer_examples.astronomy,
  'Protein folding': explorer_examples.biology,
  'Quantum systems': explorer_examples.physics,
  'Scientific language models': explorer_examples.language,
  'Graph structure': explorer_examples.math
};
for (const [label, text] of Object.entries(generationExamples)) generation_example.add(new Option(label, text));
document.getElementById('prompt').before(generation_example);
generation_example.addEventListener('change', () => {
  if (generation_example.value) {
    document.getElementById('mode').value = 'continue';
    document.getElementById('prompt').disabled = false;
    document.getElementById('prompt').value = generation_example.value;
  }
});
explorerNav.className = 'nav';
explorerNav.dataset.page = 'prediction_explorer';
explorerNav.textContent = 'Prediction explorer';
document.querySelector('aside .sidefoot').before(explorerNav);
explorerNav.addEventListener('click', () => {
  document.querySelectorAll('.nav,.page').forEach(element => element.classList.remove('active'));
  explorerNav.classList.add('active');
  document.getElementById('prediction_explorer').classList.add('active');
  document.getElementById('crumb').textContent = 'PREDICTION EXPLORER';
  window.scrollTo(0, 0);
});

document.getElementById('explorer_run').addEventListener('click', async () => {
  const button = document.getElementById('explorer_run');
  const status = document.getElementById('explorer_status');
  const predictions = document.getElementById('explorer_predictions');
  const comparison = document.getElementById('explorer_comparison');
  const text = document.getElementById('explorer_text').value;
  const strategy = document.getElementById('explorer_strategy').value;
  const comparisonStrategy = document.getElementById('explorer_comparison_strategy').value;
  button.disabled = true;
  status.textContent = 'Loading both checkpoints and scoring the passage…';
  predictions.replaceChildren();
  comparison.replaceChildren();
  try {
    const response = await fetch('/api/prediction-explorer', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, strategy, comparison_strategy: comparisonStrategy, seed: Number(document.getElementById('explorer_seed').value)})
    });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Please enter a valid passage.');
    for (const prediction of data.models[strategy].predictions) {
      const row = document.createElement('div');
      row.className = 'barrow';
      const label = document.createElement('span');
      label.textContent = JSON.stringify(prediction.text) || `#${prediction.id}`;
      const track = document.createElement('div');
      track.className = 'track';
      const bar = document.createElement('div');
      bar.className = 'bar';
      bar.style.width = `${prediction.probability * 100}%`;
      track.append(bar);
      const value = document.createElement('span');
      value.textContent = `${(prediction.probability * 100).toFixed(2)}%`;
      row.append(label, track, value);
      predictions.append(row);
    }
    for (const [index, name] of [strategy, comparisonStrategy].entries()) {
      const result = data.models[name];
      const card = document.createElement('div');
      const heading = document.createElement('h3');
      heading.textContent = `${names[name]} · ${result.mean_surprisal.toFixed(2)} nats/token`;
      const passage = document.createElement('p');
      passage.style.lineHeight = '2.2';
      passage.style.whiteSpace = 'pre-wrap';
      let position = 0;
      for (const token of result.tokens) {
        if (token.start > position) passage.append(document.createTextNode(text.slice(position, token.start)));
        const span = document.createElement('span');
        span.textContent = text.slice(Math.max(position, token.start), token.end);
        if (token.surprisal !== null) {
          const intensity = Math.min(token.surprisal / 12, 1) * 0.65;
          span.style.backgroundColor = index === 0 ? `rgba(168,239,204,${intensity})` : `rgba(184,166,255,${intensity})`;
          span.title = `${token.surprisal.toFixed(2)} nats`;
        } else span.title = 'First token: unscored';
        passage.append(span);
        position = Math.max(position, token.end);
      }
      passage.append(document.createTextNode(text.slice(position)));
      card.append(heading, passage);
      comparison.append(card);
    }
    status.textContent = `Showing seed ${data.seed}; hover a highlighted token for its surprisal.`;
  } catch (error) {
    status.textContent = `Unable to explore: ${error.message}`;
  } finally {
    button.disabled = false;
  }
});
