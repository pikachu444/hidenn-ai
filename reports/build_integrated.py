"""Rebuild the shareable Korean report from tracked, non-private inputs only."""
from pathlib import Path
import re
import base64
import json
from markdown_it import MarkdownIt
import build_products_chapter as products
import build_solver_rebaseline as baseline

R=Path(__file__).resolve().parent
ROOT=R.parent
DOCS=ROOT/'docs'
aux=ROOT/'work'/'report'
aux.mkdir(parents=True,exist_ok=True)
md=MarkdownIt("commonmark").enable("table")


def data(path):
    return json.loads((R/path).read_text())


def image(path):
    return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()


def chapter_md(path):
    raw=(R/path).read_text().split('## 재현 방법')[0].split('## 5. 결과 및 재현')[0]
    html=md.render(raw)
    html=re.sub(r'<h1>.*?</h1>', '',html)
    html=re.sub(r'<h2>(?:\d+\. )?(.*?)</h2>',r'<h3>\1</h3>',html)
    html=re.sub(r'<a href="(?!https?://)[^"]+">(.*?)</a>',r'\1',html)
    return re.sub(r'src="([^"]+\.png)"',lambda m:'src="'+image((R/path).parent/m[1])+'"',html)


def make():
    original=(DOCS/'hidenn_report_ko.html').read_text()
    parts=products.chapter()
    extra=(R/'products_discussion_ko.html').read_text().split('<!--SPLIT-->')
    parts=parts.replace('<!--E9_DISCUSSION-->',extra[0]).replace('<!--PRODUCTS_SUMMARY-->',extra[1])
    # Keep the final E5 run in one place. Replace the former pilot and its run time.
    parts=parts[:parts.index('<h3>11.3')]+'''<h3>11.3 기준해 검증</h3>
    <p>평면 변형률 Taylor 시험의 최종 OpenCourant 기준해는 113,544사이클에서 종료됐습니다.
    최종 길이는 21.5725 mm, 최대 반폭은 12.6755 mm입니다. Windows PC에서 전처리 포함 1,054.3초가 걸렸습니다.
    이 시험의 상세 비교는 8.8절에 수록했습니다.</p>'''+parts[parts.index('<h3>11.4'):]
    parts=parts.replace('격자 4×4×4(조립 64회','격자 3×3×3(조립 27회')
    base=aux/'assembled.html'
    base.write_text(original[:original.index('<section id="s11">')]+parts+'<h2>12. 한계</h2>')
    baseline.main(base,aux/'checked.html')
    src=(aux/'checked.html').read_text()
    def block(tag):
        return src.split(f'<!--REBASE-{tag}-START-->')[1].split(f'<!--REBASE-{tag}-END-->')[0]
    parts=parts[parts.index('</h2>')+5:]+block("E10")
    sections=[]
    def add(idx,title,body):
        sections.append((idx,title,body))
    add(1,'연구 범위와 결론','''<p>동일한 절점에서 더 정확한 변위를 얻는지, 설계 변수가 바뀔 때 반복 계산을 줄일 수 있는지 평가했습니다.
    모든 수치는 공개 기법의 독립 구현과 비교 해석 결과입니다. 상용 제품의 성능 보증으로 해석할 수 없습니다.</p>
    <div class="grid"><div><b>22.69%</b>초탄성 하우징의 변위장 오차<br>같은 자유도 TET4는 61.14%</div>
    <div><b>0.98%</b>같은 요소 크기 TET10의 오차<br>시간 25.45초, C-HiDeNN 91.21초</div>
    <div><b>0.79%</b>Cook 보의 축변위 이력 오차<br>국부 응력 이력 오차는 12.34%</div></div>
    <p>하우징 설계에는 우선 TET10을 권합니다. C-HiDeNN은 고정된 절점 수에서 개선 효과를 보였지만,
    성능 평가는 고차 요소까지 포함해야 합니다. 충돌에서는 전체 형상과 국부 소성, 에너지의 정확도를 따로 봐야 합니다.</p>
    <p>14장의 탄소성 하우징 시험에서 C-HiDeNN의 변위장 오차는 3.73%였지만 반력 오차는 63.77%였습니다. 3차원 구리 봉에서도 길이 차이는 0.76%, 최대 반경 차이는 26.29%였습니다. 평판의 하중 조합 시험에서는 두 기저 해의 선형 중첩이 가장 간단했습니다.</p>''')
    add(2,'계산과 학습의 구분','''<p>C-HiDeNN은 주어진 하중에서 평형식 또는 운동방정식을 풉니다. TD는 설계 변수에 따른 해를 미리 분해합니다.
    Crashtral-lite와 PhysicsNeMo 모델은 해석 표본으로 학습합니다. 따라서 학습·사전 계산 비용, 새 조건의 단일 질의 시간,
    설계 범위 밖의 오차를 각각 평가해야 합니다.</p>''')
    for i in (3,4,5):
        text=original.split(f'<section id="s{i}">')[1].split('</section>')[0]
        title,body=text.split('</h2>',1)
        add(i,title.split('. ',1)[1],body)
    add(6,'검증 근거와 한계','''<p>공개된 3차원 초탄성 예제의 형상과 하중을 재구성했습니다. 원 논문의 메시, 계측점과 원시 이력을 직접 복제할 수 없어
    오차의 기준은 별도로 계산했습니다. 마찰·탄소성과 셸 문제는 이번 연구가 설계한 추가 시험입니다.</p>''')
    add(7,'해석 및 평가 방법','''<p>정적·열 및 암시적 동해석의 일반 유한요소 결과는 CalculiX, 양해법·충돌·접촉은 OpenCourant로 계산했습니다.
    절점 변위장 상대 L2 오차는 공통 평가 위치에서 차이 벡터의 노름을 기준 벡터 노름으로 나눕니다.
    절점 평균 오차는 각 절점의 벡터 차이 크기를 평균합니다. 하중과 응력 등 국부 지표는 해석별로 명시합니다.</p>''')
    e2=data("e2/results.json")["rows"]
    rows=[[r["method"].split(" (")[0],r["n_sims"],f'{r["mean"]:.3%}',f'{r["offline_s"]:.3f}'] for r in e2 if r['n_sims'] is not None]
    e2b=[data(f'e2b/D{i}.json')['td'][-1] for i in (2,4)]
    add(8,'기초 실험 E1~E7','''<h3>8.1~8.7 실험 구성과 매개변수 시험</h3>
    <p>E1은 응력집중, E2는 설계 매개변수, E3·E4는 대변형과 진동, E5~E7은 충돌·접촉·압궤를 다룹니다.
    이전 E2의 Q1 비교 자료는 자체 기준의 초기 실험이므로 독립 솔버 검증 집계에서 제외합니다.</p>'''
    +baseline.tab(['E2 방법','학습 표본','평균 오차','사전 계산 (초)'],rows)
    +f'<p>추가 실험 E2b에서 마지막 TD 모드의 평균 오차는 2변수 {e2b[0]["mean"]:.3%}, 4변수 {e2b[1]["mean"]:.3%}입니다.</p>'+block('88'))
    add(9,'대표 지표 비교',block('9'))
    add(10,'충돌 결과를 읽는 방법','''<p>E5는 구리 막대의 단면을 평면 변형률로 가정했습니다. 3차원 원형 봉의 최대 반경과 직접 비교하지 않습니다.
    강체벽 제약, 두 변형체 간의 마찰 접촉, 얇은 셸의 좌굴은 서로 다른 검증 대상입니다. 절점 수가 같아도 요소 구성, 적분, 접촉 처리가 다릅니다.</p>''')
    add(11,'제품 설계와 요소 선택 E8~E10',parts)
    add(12,'3차원 선형 하우징',chapter_md('e10/chidenn_housing_ko.md'))
    add(13,'3차원 비선형 해석과 경사 충돌',chapter_md('nonlinear/README.md'))
    if (R/'followup/README.md').exists():
        add(14,'추가 실험과 학습 모델의 비교',chapter_md('followup/README.md'))
    add(15,'근거 자료',original.split('<h2>12. 참고문헌과 자료</h2>')[1].split('</section>')[0])
    links=''.join(f'<a href="#s{i}">{i:02d}　{t}</a>' for i,t,_ in sections)
    article=''.join(f'<section id="s{i}"><h2>{i}. {t}</h2>{b}</section>' for i,t,b in sections)
    article=article.replace('<table','<div class="scroll"><table').replace('</table>','</table></div>')
    markup='''<!doctype html><html lang="ko"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>HiDeNN 계열 기법과 유한요소법의 비교 검증</title>
    <style>body{margin:0;color:#1f3247;background:#f2f5f7;font:16px/1.78 "Noto Sans CJK KR","Malgun Gothic",sans-serif;word-break:keep-all}
    header{background:#102f45;color:white;padding:3em max(5%,calc(50% - 540px))}
    header small{color:#80e4d0;letter-spacing:.08em}h1{font-size:clamp(26px,4vw,40px);line-height:1.4}
    main{max-width:1080px;margin:auto;padding:0 4vw 60px}nav,section{padding:24px clamp(15px,3vw,35px);margin:20px 0;background:white;border:1px solid #dfe7ec;border-radius:10px}
    nav{display:grid;grid-template-columns:repeat(2,1fr);gap:.5rem;font-size:14px}a{color:#046d70;text-underline-offset:4px}nav a{text-decoration:none}
    h2,h3,h4{line-height:1.45}h2{margin:0 0 22px;border-bottom:2px solid #197d7a;padding-bottom:14px}h3{margin:2em 0 .6em;color:#006960}
    h4{margin:1.8em 0 .4em}img{max-width:100%;height:auto}figure{margin:16px 0}figcaption,.note,small{color:#586a79;font-size:14px}.eq,.scroll{overflow:auto}
    table{width:100%;font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:9px;text-align:right;min-width:60px;border-bottom:1px solid #dae4e9}td:first-child,th:first-child{text-align:left}
    th{background:#14394d;color:#fff}tr:nth-child(odd){background:#f3f7f9}code{overflow-wrap:anywhere}
    .grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.grid div,.box,.warn{background:#e9f6f3;padding:15px;font-size:14px}.grid b{display:block;color:#016c60;font-size:30px}
    @media(max-width:740px){nav,.grid{grid-template-columns:1fr}body{font-size:15px}}
    @media print{nav{display:none}section{border:0;padding:0}h2,h3,h4{break-after:avoid}figure,tr{break-inside:avoid}table{font-size:9pt}td,th{min-width:0;padding:4px}.scroll{overflow:visible}th{color:#132c42}}</style>
    <script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']]}};</script>
    <script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    </head><body><header><small>수치해석 비교 연구　 /　 2026. 12.</small><h1>HiDeNN 계열 기법과 유한요소법의 비교 검증</h1>
    정적·열 해석부터 3차원 탄소성 충돌까지의 계산 정확도와 비용</header><main><nav>'''+links+'</nav>'+article+'</main></body></html>'
    path=DOCS/'hidenn_integrated_ko.html'
    path.write_text(markup)
    print(path.name,len(markup),markup.count('<table'),markup.count('<img'))


if __name__=='__main__':
    make()
