---
name: project-overview
description: خريطة مستودع نفس الإنسان والمخ الواحد. اقرأها قبل أي تعديل فيه.
---

# خريطة المستودع

numpy وحده، والأوزان المدرَّبة في `weights/*.npz`، ونتيجة كل امتحان في `weights/*.md`. الشرح الكامل في `README.md`.

| الملفات | العمل |
|---|---|
| `nafs.py` `train.py` `build_data.py` | محاور النفس |
| `language.py` `tongue.py` `sentence.py` | الكلمة والصوت والجملة |
| `hippocampus.py` `awareness.py` `motor.py` `pfc/` | الذاكرة والوعي والحركة والتخطيط |
| `workspace.py` `mind.py` `train_workspace.py` | المخ الواحد: المنافسة، والفائز يصل الجميع |
| `feelings.py` `plastic.py` `voice.py` | المشاعر من الجسد، والتعلّم المستمر وحفظه، والقول |
| `exam_*.py` `compare_zubair.py` | الامتحانات، وتحتاج نسخة من مستودع زبير بجوار هذا |

## قرارات وأخطاء لا تُكرَّر

- الحركة تعوّدت على `awareness.npz` بعينه. إن أُعيد تدريب الوعي فشغّل `train_motor.py adapt`، ثم `train_workspace.py`.
- رفع أي `*.py` يشغّل التدريب في GitHub Actions ويبدّل `awareness.npz`. ارفع بـ`[skip ci]` ما دام الأمر كذلك.
- التعلّم المستمر بلا بوابة المفاجأة يضرّ الجسد في عالم لا يتغير (D ‏0.07 بدل 0.02). لا تُزل `openness`.
- المشاعر داخل المنافسة لم تنفع ولم تضر، فلا يقرؤها قرار.
- الشرط يُكتب قبل الامتحان، والخرائط جديدة لكل امتحان، والنتيجة تُكتب كما هي.
- `ruff format --line-length 120`.
