"""Write LoRA training pairs (question -> SQL) for OULAD from templates.

Templates were written from the schema and data dictionary. Any pair whose SQL matches a dev or hold-out
gold query (after normalising), or whose question is too close to an eval question, is dropped.
On the Mac, --db also drops pairs whose SQL fails or returns only zero/NULL.

python gen_train.py --db data/oulad.db   ->  data/train.jsonl, data/valid.jsonl, data/leakage.json
"""
import argparse, difflib, json, random, re, sqlite3
from pathlib import Path

M = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
P = ["2013B", "2013J", "2014B", "2014J"]
R = ["East Anglian Region", "Scotland", "North Western Region", "South East Region", "West Midlands Region", "Wales",
     "North Region", "South Region", "Ireland", "South West Region", "East Midlands Region", "Yorkshire Region", "London Region"]
FR = ["Pass", "Fail", "Withdrawn", "Distinction"]
AB = {"0-35": ("under 35", "35 yaş altı"), "35-55": ("aged 35 to 55", "35-55 yaş arası"), "55<=": ("aged 55 or over", "55 yaş ve üstü")}
HE = {"No Formal quals": ("no formal qualifications", "resmi eğitimi olmayan"),
      "Lower Than A Level": ("below A level", "A level altı eğitimli"),
      "A Level or Equivalent": ("A level or equivalent", "A level veya dengi eğitimli"),
      "HE Qualification": ("a higher-education qualification", "yükseköğretim mezunu"),
      "Post Graduate Qualification": ("a postgraduate qualification", "lisansüstü eğitimli")}
IMD = ["0-10%", "10-20", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
AT = {"TMA": ("tutor-marked assignment (TMA)", "öğretmen notlu ödev (TMA)"), "CMA": ("computer-marked assessment (CMA)", "bilgisayar notlu ödev (CMA)"),
      "Exam": ("exam", "sınav")}
ACT = ["resource", "subpage", "oucontent", "url", "forumng", "quiz", "page", "homepage", "ouwiki", "glossary"]
G = {"M": ("male", "erkek"), "F": ("female", "kadın")}
PASS = "final_result IN ('Pass','Distinction')"
KEY = "si.code_module=r.code_module AND si.code_presentation=r.code_presentation AND si.id_student=r.id_student"
SA = "JOIN assessments a ON a.id_assessment=sa.id_assessment"
SA_SI = SA + " JOIN studentInfo si ON si.id_student=sa.id_student AND si.code_module=a.code_module AND si.code_presentation=a.code_presentation"


def imd_label(v):  # what a person types: always with %
    return v if v.endswith("%") else v + "%"


def templates(r):
    """Yields (en, tr, sql). One call = one random fill of every template."""
    m, p, reg, fr, k = r.choice(M), r.choice(P), r.choice(R), r.choice(FR), r.choice([3, 5, 10])
    ab, (ab_en, ab_tr) = r.choice(list(AB.items()))
    he, (he_en, he_tr) = r.choice(list(HE.items()))
    at, (at_en, at_tr) = r.choice(list(AT.items()))
    g, (g_en, g_tr) = r.choice(list(G.items()))
    imd, act = r.choice(IMD), r.choice(ACT)
    fr2 = r.choice([f for f in FR if f != fr])
    yield (f"How many enrolments are there in module {m}?", f"{m} modülünde kaç kayıt var?",
           f"SELECT COUNT(*) FROM studentInfo WHERE code_module='{m}'")
    yield (f"How many students enrolled in {m} {p}?", f"{m} {p} sunumuna kaç öğrenci kayıtlı?",
           f"SELECT COUNT(*) FROM studentInfo WHERE code_module='{m}' AND code_presentation='{p}'")
    yield (f"How many enrolments in {reg} ended with {fr}?", f"{reg} bölgesinde kaç kayıt {fr} ile bitti?",
           f"SELECT COUNT(*) FROM studentInfo WHERE region='{reg}' AND final_result='{fr}'")
    yield (f"How many {g_en} students are {ab_en}?", f"{ab_tr} kaç {g_tr} kayıt var?",
           f"SELECT COUNT(*) FROM studentInfo WHERE gender='{g}' AND age_band='{ab}'")
    yield (f"How many enrolments are from students with {he_en} in module {m}?", f"{m} modülünde {he_tr} kaç kayıt var?",
           f"SELECT COUNT(*) FROM studentInfo WHERE highest_education='{he}' AND code_module='{m}'")
    yield (f"How many enrolments fall in the {imd_label(imd)} IMD band in {m}?", f"{m} modülünde IMD dilimi {imd_label(imd)} olan kaç kayıt var?",
           f"SELECT COUNT(*) FROM studentInfo WHERE imd_band='{imd}' AND code_module='{m}'")
    yield (f"What is the pass rate in {reg} (percent, one decimal)?", f"{reg} bölgesinin başarı oranı yüzde kaç (bir ondalık)?",
           f"SELECT ROUND(100.0*SUM({PASS})/COUNT(*),1) FROM studentInfo WHERE region='{reg}'")
    yield (f"What share of {g_en} enrolments ended in {fr} (percent, one decimal)?", f"{g_tr} kayıtların yüzde kaçı {fr} ile bitti (bir ondalık)?",
           f"SELECT ROUND(100.0*SUM(final_result='{fr}')/COUNT(*),1) FROM studentInfo WHERE gender='{g}'")
    yield (f"Pass rate per age band, in percent with one decimal?", f"Yaş grubuna göre başarı oranı (yüzde, bir ondalık)?",
           f"SELECT age_band, ROUND(100.0*SUM({PASS})/COUNT(*),1) FROM studentInfo GROUP BY age_band")
    yield (f"How many enrolments are there per final result in {m} {p}?", f"{m} {p} sunumunda her sonuçtan kaç kayıt var?",
           f"SELECT final_result, COUNT(*) FROM studentInfo WHERE code_module='{m}' AND code_presentation='{p}' GROUP BY final_result")
    yield (f"Which {k} regions have the most {fr} enrolments?", f"En çok {fr} kaydı olan {k} bölge hangisi?",
           f"SELECT region FROM studentInfo WHERE final_result='{fr}' GROUP BY region ORDER BY COUNT(*) DESC LIMIT {k}")
    yield (f"What is the average number of studied credits in module {m}?", f"{m} modülünde ortalama kredi kaç?",
           f"SELECT AVG(studied_credits) FROM studentInfo WHERE code_module='{m}'")
    yield (f"How many distinct students are enrolled in module {m}?", f"{m} modülünde kaç farklı öğrenci var?",
           f"SELECT COUNT(DISTINCT id_student) FROM studentInfo WHERE code_module='{m}'")
    yield (f"How many enrolments in {m} had at least {k % 3 + 1} previous attempts?", f"{m} modülünde en az {k % 3 + 1} kez önceden denemiş kaç kayıt var?",
           f"SELECT COUNT(*) FROM studentInfo WHERE code_module='{m}' AND num_of_prev_attempts>={k % 3 + 1}")
    yield (f"How many students with a disability ended with {fr}?", f"Engelli öğrencilerden kaçı {fr} ile bitirdi?",
           f"SELECT COUNT(*) FROM studentInfo WHERE disability='Y' AND final_result='{fr}'")
    yield (f"How many {g_en} students passed module {m}?", f"{m} modülünü geçen kaç {g_tr} kayıt var?",
           f"SELECT COUNT(*) FROM studentInfo WHERE gender='{g}' AND code_module='{m}' AND {PASS}")
    yield (f"Compare {fr} and {fr2} counts in module {m}.", f"{m} modülünde {fr} ve {fr2} sayılarını karşılaştır.",
           f"SELECT final_result, COUNT(*) FROM studentInfo WHERE code_module='{m}' AND final_result IN ('{fr}','{fr2}') GROUP BY final_result")
    yield (f"How long is presentation {m} {p} in days?", f"{m} {p} sunumu kaç gün sürüyor?",
           f"SELECT module_presentation_length FROM courses WHERE code_module='{m}' AND code_presentation='{p}'")
    yield (f"Which presentations of module {m} exist?", f"{m} modülünün hangi sunumları var?",
           f"SELECT code_presentation FROM courses WHERE code_module='{m}'")
    yield (f"How many {at_en}s does {m} {p} have?", f"{m} {p} sunumunda kaç {at_tr} var?",
           f"SELECT COUNT(*) FROM assessments WHERE code_module='{m}' AND code_presentation='{p}' AND assessment_type='{at}'")
    yield (f"What is the total weight of {at} assessments in {m} {p}?", f"{m} {p} sunumunda {at} ağırlıklarının toplamı kaç?",
           f"SELECT SUM(weight) FROM assessments WHERE code_module='{m}' AND code_presentation='{p}' AND assessment_type='{at}'")
    yield (f"What is the average {at} score in module {m}?", f"{m} modülünde ortalama {at} notu kaç?",
           f"SELECT AVG(sa.score) FROM studentAssessment sa {SA} WHERE a.assessment_type='{at}' AND a.code_module='{m}'")
    yield (f"How many assessment submissions were made in {m} {p}?", f"{m} {p} sunumunda kaç ödev/sınav teslimi yapıldı?",
           f"SELECT COUNT(*) FROM studentAssessment sa {SA} WHERE a.code_module='{m}' AND a.code_presentation='{p}'")
    yield (f"How many submissions in {m} scored below {40 + k}?", f"{m} modülünde {40 + k} altında not alan kaç teslim var?",
           f"SELECT COUNT(*) FROM studentAssessment sa {SA} WHERE a.code_module='{m}' AND sa.score<{40 + k}")
    yield (f"How many late submissions were there in module {m}?", f"{m} modülünde kaç geç teslim var?",
           f"SELECT COUNT(*) FROM studentAssessment sa {SA} WHERE a.code_module='{m}' AND a.date IS NOT NULL AND sa.date_submitted>a.date")
    yield (f"What is the average assessment score of {g_en} students?", f"{g_tr} öğrencilerin ortalama notu kaç?",
           f"SELECT AVG(sa.score) FROM studentAssessment sa {SA_SI} WHERE si.gender='{g}'")
    yield (f"What is the average score of students who ended with {fr} in module {m}?", f"{m} modülünde {fr} ile bitirenlerin ortalama notu kaç?",
           f"SELECT AVG(sa.score) FROM studentAssessment sa {SA_SI} WHERE si.final_result='{fr}' AND a.code_module='{m}'")
    yield (f"Average {at} score by age band?", f"Yaş grubuna göre ortalama {at} notu?",
           f"SELECT si.age_band, AVG(sa.score) FROM studentAssessment sa {SA_SI} WHERE a.assessment_type='{at}' GROUP BY si.age_band")
    yield (f"How many distinct students submitted a {at} in {m} {p}?", f"{m} {p} sunumunda {at} teslim eden kaç farklı öğrenci var?",
           f"SELECT COUNT(DISTINCT sa.id_student) FROM studentAssessment sa {SA} WHERE a.code_module='{m}' AND a.code_presentation='{p}' AND a.assessment_type='{at}'")
    yield (f"How many {act} materials are there in {m} {p}?", f"{m} {p} sunumunda kaç {act} materyali var?",
           f"SELECT COUNT(*) FROM vle WHERE activity_type='{act}' AND code_module='{m}' AND code_presentation='{p}'")
    yield (f"Which activity types does module {m} use, with their counts?", f"{m} modülü hangi materyal türlerinden kaçar tane kullanıyor?",
           f"SELECT activity_type, COUNT(*) FROM vle WHERE code_module='{m}' GROUP BY activity_type")
    yield (f"How many clicks did {act} materials get in {m} {p}?", f"{m} {p} sunumunda {act} materyallerine kaç tıklama geldi?",
           f"SELECT SUM(s.sum_click) FROM studentVle s JOIN vle v ON v.id_site=s.id_site WHERE v.activity_type='{act}' AND s.code_module='{m}' AND s.code_presentation='{p}'")
    yield (f"What is the total number of clicks in {m} {p}?", f"{m} {p} sunumunda toplam tıklama sayısı kaç?",
           f"SELECT SUM(sum_click) FROM studentVle WHERE code_module='{m}' AND code_presentation='{p}'")
    yield (f"How many distinct students used the VLE in {m} {p}?", f"{m} {p} sunumunda VLE'yi kullanan kaç farklı öğrenci var?",
           f"SELECT COUNT(DISTINCT id_student) FROM studentVle WHERE code_module='{m}' AND code_presentation='{p}'")
    yield (f"What is the average total clicks per student who ended with {fr} in {m} {p}?", f"{m} {p} sunumunda {fr} ile bitirenlerin öğrenci başına ortalama toplam tıklaması kaç?",
           f"SELECT AVG(t) FROM (SELECT SUM(s.sum_click) AS t FROM studentVle s JOIN studentInfo si ON si.code_module=s.code_module AND si.code_presentation=s.code_presentation AND si.id_student=s.id_student WHERE si.final_result='{fr}' AND s.code_module='{m}' AND s.code_presentation='{p}' GROUP BY s.id_student)")
    yield (f"How many enrolments in {m} unregistered?", f"{m} modülünde kaç kayıt silindi?",
           f"SELECT COUNT(*) FROM studentRegistration WHERE code_module='{m}' AND date_unregistration IS NOT NULL")
    yield (f"What is the average registration day in {m} {p}?", f"{m} {p} sunumunda ortalama kayıt günü kaç?",
           f"SELECT AVG(date_registration) FROM studentRegistration WHERE code_module='{m}' AND code_presentation='{p}'")
    yield (f"How many {fr} enrolments in {m} registered after the course started?", f"{m} modülünde ders başladıktan sonra kayıt olan kaç {fr} kayıt var?",
           f"SELECT COUNT(*) FROM studentInfo si JOIN studentRegistration r ON {KEY} WHERE si.code_module='{m}' AND si.final_result='{fr}' AND r.date_registration>0")
    yield (f"What is the average unregistration day of students in {reg}?", f"{reg} bölgesindeki öğrencilerin ortalama kayıt silme günü kaç?",
           f"SELECT AVG(r.date_unregistration) FROM studentInfo si JOIN studentRegistration r ON {KEY} WHERE si.region='{reg}'")
    yield (f"Which module has the most enrolments in {p}?", f"{p} döneminde en çok kaydı olan modül hangisi?",
           f"SELECT code_module FROM studentInfo WHERE code_presentation='{p}' GROUP BY code_module ORDER BY COUNT(*) DESC LIMIT 1")
    yield (f"List modules by pass rate in {p}, highest first (percent, one decimal).", f"{p} döneminde modülleri başarı oranına göre büyükten küçüğe sırala (yüzde, bir ondalık).",
           f"SELECT code_module, ROUND(100.0*SUM({PASS})/COUNT(*),1) AS r FROM studentInfo WHERE code_presentation='{p}' GROUP BY code_module ORDER BY r DESC, code_module")


def norm_sql(s):
    return re.sub(r"\s+", " ", s.strip().rstrip(";")).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db"); ap.add_argument("--rounds", type=int, default=40); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    r = random.Random(a.seed)
    evalq = [json.loads(l) for f in ("questions.jsonl", "questions_holdout.jsonl", "questions_tr.jsonl", "questions_holdout_tr.jsonl")
             for l in open(f, encoding="utf-8")]
    gold_sql = {norm_sql(q["gold_sql"]) for q in evalq}
    eval_texts = [q["question"].lower() for q in evalq]
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True) if a.db else None
    pairs, seen, drop = [], set(), {"same_sql_as_eval": 0, "question_too_close": 0, "sql_error": 0, "empty_result": 0}
    for _ in range(a.rounds):
        for en, tr, sql in templates(r):
            for q in (en, tr):
                key = (q, norm_sql(sql))
                if key in seen:
                    continue
                seen.add(key)
                if norm_sql(sql) in gold_sql:
                    drop["same_sql_as_eval"] += 1; continue
                if max(difflib.SequenceMatcher(None, q.lower(), t).ratio() for t in eval_texts) > 0.85:
                    drop["question_too_close"] += 1; continue
                if con:
                    try:
                        rows = con.execute(sql).fetchmany(50)
                    except sqlite3.Error:
                        drop["sql_error"] += 1; continue
                    if not rows or all(all(v in (None, 0) for v in row) for row in rows):
                        drop["empty_result"] += 1; continue
                pairs.append({"question": q, "sql": sql})
    r.shuffle(pairs)
    out = Path("data"); out.mkdir(exist_ok=True)
    nv = max(1, len(pairs) // 10)
    system = None
    if con:  # chat format for mlx_lm.lora: same system prompt and user turn as agent.answer (schema only, no dictionary)
        import agent
        system = agent.schema_text(con, use_dict=False)
    for name, part in (("valid", pairs[:nv]), ("train", pairs[nv:])):
        with open(out / f"{name}.pairs.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in part)
        if system:
            with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps({"messages": [{"role": "system", "content": system},
                                                      {"role": "user", "content": f"Question: {x['question']}"},
                                                      {"role": "assistant", "content": x["sql"]}]}, ensure_ascii=False) + "\n"
                             for x in part)
    (out / "leakage.json").write_text(json.dumps({"kept": len(pairs), "dropped": drop}, indent=1))
    print(len(pairs), "pairs kept;", drop)


if __name__ == "__main__":
    main()
