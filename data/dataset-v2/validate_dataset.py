import csv, json, hashlib, re
from pathlib import Path
import fitz
from generate_policy_pdfs import HEADS
ROOT=Path(__file__).resolve().parent
norm=lambda s:' '.join(s.split())
rows=list(csv.DictReader((ROOT/'synthetic_insurance_policies_manifest.csv').open(encoding='utf-8-sig')))
assert len(rows)==60 and len({r['doc_id'] for r in rows})==60
assert hashlib.sha256((ROOT/'synthetic_insurance_policies_manifest.csv').read_bytes()).hexdigest()=='b03122ef0b8c8ee753e1496c933d3715c1e8268077223f72261243025308e9fe'
texts={}; words=[]; sizes=[]
for r in rows:
 p=ROOT/'synthetic_policy_pdfs'/r['policy_type']/f"{r['doc_id']}.pdf"
 with fitz.open(p) as d:
  assert len(d)==6
  pages=[norm(x.get_text()) for x in d]; text=' '.join(pages); words.append(len(text.split())); texts[r['doc_id']]=pages
  assert norm(r['policy_wording_summary']) in text, r['doc_id']
  for j,h in enumerate(HEADS): assert f'{j+1}. {h}' in pages[j//2]
  for page in d:
   for b in page.get_text('blocks'):
    assert b[0]>=35 and b[2]<=page.rect.width-35 and b[1]>=20 and b[3]<=page.rect.height-15
assert len(list((ROOT/'synthetic_policy_pdfs').rglob('*.pdf')))==60
cases=json.loads((ROOT/'evaluation/pdf_retrieval_golden_dataset.json').read_text())
for c in cases: assert norm(c['expected_answer']) in texts[c['doc_id']][c['page']-1],c['id']
print(f'PASS: 60 PDFs, 360 pages, 720 headings, original summaries and manifest hash, text bounds, {len(cases)} evidence checks; words/PDF {min(words)}-{max(words)}')
