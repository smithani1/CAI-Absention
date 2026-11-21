# Scoring materials

- `scoring_rubric_full.md`: rubric (Part A) and rules addendum (Part B) used by both human scorers and both judge models. Its header lists the original scorer split. The final design is: Sahil and Abdel each score the same 40 replies of the 192 run; Claude (primary) and Astra score all 144 replies of both runs.
- `label_sahil.html`, `label_abdel.html`: browser tools used for the human labels. They show only blind sheet fields.

Judge prompt: both judge models (Astra and Claude) were given `scoring_rubric_full.md` as their instructions, the same file the human scorers used, together with the blind score sheet. There is no separate judge prompt file.

Still to add: the exact model versions for Astra and Claude, and any wrapper text sent with the rubric.

Labels are in `milestone/labels/`.
