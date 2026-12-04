"""
PromptEvaluator — outil d'évaluation de prompts.

Reconstitution de la classe fournie par le cours « Building with the Claude API »
(section 5, notebook 001_prompting.ipynb, plus disponible depuis le passage sur
academy.claude.com). Écrite d'après la description des leçons, pas d'après le
fichier d'origine : les noms publics (PromptEvaluator, generate_dataset,
run_evaluation, prompt_inputs_spec, extra_criteria, run_prompt_function,
dataset_file, max_concurrent_tasks) sont ceux du cours ; l'intérieur est le nôtre.

Ce que fait l'outil, avec les notions des notebooks 04 à 07 :
  - generate_dataset : génère le jeu de test (notebook 04), mais chaque cas
    porte des entrées de prompt (prompt_inputs) et ses propres critères de
    réussite (solution_criteria) ;
  - run_evaluation   : fait tourner ton run_prompt sur chaque cas (notebook 05),
    le fait noter par un modèle (notebook 06) et calcule la moyenne, plusieurs
    cas à la fois.

Différences assumées avec le cours :
  - le JSON est obtenu par schéma (output_config), pas par prefill ;
  - un cas « réussit » à partir de 7/10 (le cours ne donne pas de seuil) ;
  - une violation des extra_criteria plafonne la note à 3.
"""

import html
import json
import statistics
from concurrent.futures import ThreadPoolExecutor

from anthropic import Anthropic

PASS_THRESHOLD = 7


class PromptEvaluator:
    def __init__(self, max_concurrent_tasks=3, model="claude-haiku-5-5", client=None):
        self.max_concurrent_tasks = max_concurrent_tasks
        self.model = model
        self.client = client or Anthropic()

    # ------------------------------------------------------------------ outils

    def _ask_json(self, prompt, schema, system=None):
        """Un appel à Claude dont la réponse est forcée par un schéma JSON."""
        params = {
            "model": self.model,
            "max_tokens": 16000,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
        if system:
            params["system"] = system
        message = self.client.messages.create(**params)
        if getattr(message, "stop_reason", None) == "max_tokens":
            raise ValueError("Réponse coupée par la limite max_tokens")
        for bloc in message.content:
            if bloc.type == "text":
                return json.loads(bloc.text)
        raise ValueError("Réponse sans bloc texte")

    # ------------------------------------------------------- 1. jeu de test

    def generate_dataset(self, task_description, prompt_inputs_spec=None,
                         output_file="dataset.json", num_cases=3):
        """Génère num_cases cas de test et les écrit dans output_file."""
        prompt_inputs_spec = prompt_inputs_spec or {}

        # Schéma d'un cas : un scénario, les entrées du prompt (une chaîne par
        # clé de prompt_inputs_spec), et 2 à 4 critères de réussite propres au cas.
        inputs_schema = {
            "type": "object",
            "properties": {key: {"type": "string"} for key in prompt_inputs_spec},
            "required": list(prompt_inputs_spec),
            "additionalProperties": False,
        }
        case_schema = {
            "type": "object",
            "properties": {
                "scenario": {"type": "string"},
                "prompt_inputs": inputs_schema,
                "solution_criteria": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["scenario", "prompt_inputs", "solution_criteria"],
            "additionalProperties": False,
        }
        schema = {
            "type": "object",
            "properties": {"cases": {"type": "array", "items": case_schema}},
            "required": ["cases"],
            "additionalProperties": False,
        }

        inputs_lines = "\n".join(f"- {key}: {desc}" for key, desc in prompt_inputs_spec.items())

        # Les cas sont générés par lots de 5 : un seul appel pour 50 cas
        # dépasserait la limite max_tokens et rendrait un JSON coupé.
        # Un lot qui échoue est retenté jusqu'à 3 fois.
        cases = []
        while len(cases) < num_cases:
            batch = min(5, num_cases - len(cases))
            already = ""
            if cases:
                already = "\n\nScenarios already covered (do NOT repeat them):\n" + "\n".join(
                    f"- {c['scenario']}" for c in cases)
            prompt = f"""Generate {batch} test cases to evaluate a prompt.

<task_description>
{task_description}
</task_description>

<prompt_inputs>
{inputs_lines}
</prompt_inputs>

For each test case:
- "scenario": one sentence describing what this case tests. Make the scenarios
  clearly different from each other (different profiles, constraints, edge cases).
- "prompt_inputs": a realistic value for every input listed above.
- "solution_criteria": 2 to 4 concrete, checkable criteria that a good answer
  to this specific case must meet.{already}"""

            for attempt in range(1, 4):
                try:
                    result = self._ask_json(
                        prompt, schema,
                        system="You design diverse, realistic test cases for prompt evaluation.",
                    )
                    break
                except (ValueError, json.JSONDecodeError) as e:
                    print(f"  lot raté ({e}), essai {attempt}/3")
                    if attempt == 3:
                        raise
            cases.extend(result["cases"][:batch])
            print(f"{len(cases)} / {num_cases} cas générés")

        for case in cases:
            case["task_description"] = task_description

        with open(output_file, "w") as f:
            json.dump(cases, f, indent=2, ensure_ascii=False)
        print(f"{len(cases)} cas écrits dans {output_file}")
        return cases

    # ------------------------------------------------------- 2. notation

    def grade_output(self, test_case, output, extra_criteria=None):
        """Fait noter une réponse par un modèle. Rend strengths, weaknesses, reasoning, score."""
        schema = {
            "type": "object",
            "properties": {
                "strengths": {"type": "array", "items": {"type": "string"}},
                "weaknesses": {"type": "array", "items": {"type": "string"}},
                "reasoning": {"type": "string"},
                "score": {"type": "integer"},
            },
            "required": ["strengths", "weaknesses", "reasoning", "score"],
            "additionalProperties": False,
        }
        criteria = "\n".join(f"- {c}" for c in test_case["solution_criteria"])
        mandatory = ""
        if extra_criteria:
            mandatory = f"""
<mandatory_criteria>
{extra_criteria}
</mandatory_criteria>
If the output violates ANY mandatory criterion, the score must be 3 or lower."""

        prompt = f"""You are an expert reviewer. Evaluate an AI-generated output.

<task_description>
{test_case["task_description"]}
</task_description>

<prompt_inputs>
{json.dumps(test_case["prompt_inputs"], ensure_ascii=False, indent=2)}
</prompt_inputs>

<output>
{output}
</output>

<solution_criteria>
{criteria}
</solution_criteria>
{mandatory}
Return:
- 1 to 3 key strengths;
- 1 to 3 key weaknesses;
- a short reasoning linking them to the score;
- an integer score from 1 to 10, where 10 means nothing to improve.
Be demanding: keep 9 and 10 for outputs without any flaw."""

        return self._ask_json(prompt, schema)

    # ------------------------------------------------------- 3. évaluation

    def _run_one(self, test_case, run_prompt_function, extra_criteria):
        try:
            output = run_prompt_function(test_case["prompt_inputs"])
            grade = self.grade_output(test_case, output, extra_criteria)
            return {
                "test_case": test_case,
                "output": output,
                "score": grade["score"],
                "reasoning": grade["reasoning"],
                "strengths": grade["strengths"],
                "weaknesses": grade["weaknesses"],
            }
        except Exception as e:  # un cas qui plante ne fait pas tomber les autres
            return {"test_case": test_case, "output": None, "score": None,
                    "reasoning": f"Erreur : {type(e).__name__}: {e}",
                    "strengths": [], "weaknesses": []}

    def run_evaluation(self, run_prompt_function, dataset_file="dataset.json",
                       extra_criteria=None, json_output_file="output.json",
                       html_output_file="output.html"):
        """Fait tourner run_prompt_function sur chaque cas, note, et résume."""
        with open(dataset_file) as f:
            dataset = json.load(f)

        # Plusieurs cas en parallèle, au plus max_concurrent_tasks à la fois.
        with ThreadPoolExecutor(max_workers=self.max_concurrent_tasks) as pool:
            results = list(pool.map(
                lambda case: self._run_one(case, run_prompt_function, extra_criteria),
                dataset,
            ))

        scores = [r["score"] for r in results if r["score"] is not None]
        errors = len(results) - len(scores)
        average = statistics.mean(scores) if scores else 0
        pass_rate = 100 * sum(s >= PASS_THRESHOLD for s in scores) / len(results)

        print(f"Score moyen : {average:.2f} / 10")
        print(f"Taux de réussite (≥ {PASS_THRESHOLD}) : {pass_rate:.0f} %")
        if errors:
            print(f"{errors} cas en erreur : voir 'reasoning' dans {json_output_file}")

        with open(json_output_file, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        with open(html_output_file, "w") as f:
            f.write(self._html_report(results, average, pass_rate))
        print(f"Détail : {json_output_file} et {html_output_file}")
        return results

    @staticmethod
    def _html_report(results, average, pass_rate):
        """Rapport HTML autonome : synthèse en haut, un tableau d'une ligne par cas."""
        e = lambda x: html.escape(str(x))

        def tone(score):
            if score is None:
                return "err"
            if score >= PASS_THRESHOLD:
                return "ok"
            return "mid" if score >= 4 else "bad"

        scores = [r["score"] for r in results if r["score"] is not None]
        errors = len(results) - len(scores)
        counts = {n: scores.count(n) for n in range(1, 11)}
        peak = max(counts.values()) or 1
        bars = "".join(
            f'<div class="bar"><span class="bn">{c or ""}</span>'
            f'<div class="fill {tone(n)}" style="height:{100 * c / peak:.0f}%"></div>'
            f'<span class="bl">{n}</span></div>'
            for n, c in counts.items()
        )

        rows = []
        for r in results:
            tc, s = r["test_case"], r["score"]
            inputs = "".join(
                f"<div><b>{e(k)}:</b> {e(v)}</div>" for k, v in tc.get("prompt_inputs", {}).items()
            )
            criteria = "".join(f"<li>{e(c)}</li>" for c in tc.get("solution_criteria", []))
            pros = "".join(f"<li>{e(x)}</li>" for x in r.get("strengths", []))
            cons = "".join(f"<li>{e(x)}</li>" for x in r.get("weaknesses", []))
            extra = ""
            if pros or cons:
                extra = (f'<details><summary>Points forts et faibles</summary>'
                         f'<ul class="pros">{pros}</ul><ul class="cons">{cons}</ul></details>')
            rows.append(f"""<tr>
<td class="scen">{e(tc.get('scenario', ''))}</td>
<td class="inputs">{inputs}</td>
<td><ul class="crit">{criteria}</ul></td>
<td class="out"><pre>{e(r.get('output') or '')}</pre></td>
<td class="sc"><span class="badge {tone(s)}">{e(s) if s is not None else '—'}</span></td>
<td class="reason">{e(r.get('reasoning', ''))}{extra}</td>
</tr>""")

        return f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prompt Evaluation Report — {average:.2f}/10</title>
<style>
:root {{
  --bg:#f4f5f7; --card:#fff; --ink:#1d2430; --muted:#6b7380; --line:#e3e6ea; --head:#2b2f36;
  --ok:#1f9d55; --ok-bg:#e3f5ea; --mid:#b8740b; --mid-bg:#fcf1dc;
  --bad:#cc3434; --bad-bg:#fbe3e3; --err:#7a7f87; --err-bg:#eceef1;
}}
* {{ box-sizing:border-box }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font:14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Helvetica, sans-serif }}
main {{ padding:36px 28px 60px }}
h1 {{ font-size:30px; margin:0 0 24px; letter-spacing:-.3px }}
.top {{ display:grid; grid-template-columns:repeat(4, 1fr) 1.6fr; gap:16px; margin-bottom:28px }}
.stat {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 22px;
  box-shadow:0 1px 2px rgba(16,24,40,.04) }}
.stat .l {{ color:var(--muted); font-size:13px; margin-bottom:6px }}
.stat .v {{ font-size:28px; font-weight:700; letter-spacing:-.4px }}
.stat .v small {{ font-size:16px; color:var(--muted); font-weight:600 }}
.dist .l {{ margin-bottom:8px }}
.bars {{ display:flex; gap:6px; align-items:flex-end; height:64px }}
.bar {{ flex:1; height:100%; display:flex; flex-direction:column; justify-content:flex-end; align-items:center; position:relative; padding-bottom:16px }}
.fill {{ width:100%; border-radius:4px 4px 1px 1px; min-height:2px }}
.fill.ok {{ background:var(--ok) }} .fill.mid {{ background:var(--mid) }} .fill.bad {{ background:var(--bad) }}
.bn {{ font-size:11px; color:var(--muted) }}
.bl {{ position:absolute; bottom:0; font-size:11px; color:var(--muted) }}
.wrap {{ background:var(--card); border:1px solid var(--line); border-radius:12px; overflow:hidden;
  box-shadow:0 1px 2px rgba(16,24,40,.04) }}
table {{ border-collapse:collapse; width:100%; table-layout:fixed }}
thead th {{ position:sticky; top:0; background:var(--head); color:#fff; text-align:left;
  font-weight:600; padding:14px 14px; font-size:14px; z-index:1 }}
th:nth-child(1) {{ width:13% }} th:nth-child(2) {{ width:12% }} th:nth-child(3) {{ width:24% }}
th:nth-child(4) {{ width:28% }} th:nth-child(5) {{ width:6%; text-align:center }} th:nth-child(6) {{ width:17% }}
td {{ padding:14px; border-top:1px solid var(--line); vertical-align:top; overflow-wrap:anywhere }}
tbody tr:nth-child(even) {{ background:#fafbfc }}
tbody tr:hover {{ background:#f2f6fb }}
.inputs div {{ margin-bottom:2px }}
.crit {{ margin:0; padding-left:16px }} .crit li {{ margin:0 0 4px }}
pre {{ margin:0; background:#f1f3f5; border:1px solid var(--line); border-radius:6px; padding:10px 12px;
  white-space:pre-wrap; font:12px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
  max-height:340px; overflow:auto }}
.sc {{ text-align:center }}
.badge {{ display:inline-block; min-width:34px; padding:4px 8px; border-radius:6px; font-weight:700 }}
.badge.ok {{ color:var(--ok); background:var(--ok-bg) }} .badge.mid {{ color:var(--mid); background:var(--mid-bg) }}
.badge.bad {{ color:var(--bad); background:var(--bad-bg) }} .badge.err {{ color:var(--err); background:var(--err-bg) }}
details {{ margin-top:10px }} summary {{ cursor:pointer; color:var(--muted); font-size:12px }}
.pros, .cons {{ margin:6px 0 0; padding-left:16px; font-size:13px }}
.pros li::marker {{ content:"+ "; color:var(--ok); font-weight:700 }}
.cons li::marker {{ content:"− "; color:var(--bad); font-weight:700 }}
@media (max-width:1000px) {{ .top {{ grid-template-columns:1fr 1fr }} .dist {{ grid-column:1 / -1 }} }}
</style></head>
<body><main>
<h1>Prompt Evaluation Report</h1>
<div class="top">
  <div class="stat"><div class="l">Total Test Cases</div><div class="v">{len(results)}</div></div>
  <div class="stat"><div class="l">Average Score</div><div class="v">{average:.2f} <small>/ 10</small></div></div>
  <div class="stat"><div class="l">Pass Rate (≥{PASS_THRESHOLD})</div><div class="v">{pass_rate:.1f}%</div></div>
  <div class="stat"><div class="l">Errors</div><div class="v">{errors}</div></div>
  <div class="stat dist"><div class="l">Score distribution</div><div class="bars">{bars}</div></div>
</div>
<div class="wrap"><table>
<thead><tr><th>Scenario</th><th>Prompt Inputs</th><th>Solution Criteria</th><th>Output</th><th>Score</th><th>Reasoning</th></tr></thead>
<tbody>{''.join(rows)}</tbody>
</table></div>
</main></body></html>"""


def report_from_json(json_file="output.json", html_file="output.html"):
    """Refait le rapport HTML à partir d'un output.json, sans rappeler l'API."""
    with open(json_file) as f:
        results = json.load(f)
    scores = [r["score"] for r in results if r["score"] is not None]
    average = statistics.mean(scores) if scores else 0
    pass_rate = 100 * sum(s >= PASS_THRESHOLD for s in scores) / len(results)
    with open(html_file, "w") as f:
        f.write(PromptEvaluator._html_report(results, average, pass_rate))
    print(f"Rapport écrit dans {html_file}")
