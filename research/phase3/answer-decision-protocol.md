# Answer-decision follow-up, fixed before training

Mixed source/grounding training still overfits short response phrasing. Test a separate grounding-only curriculum(72 unique records, no source resampling) with first-character decision loss2.0 added to normal response CE. This emphasizes whether the answer should begin YES/NO/IT, rather than scoring only common later characters.

Select on first-token CE on6 balanced fact-intervention validation questions from the three validation object families(room/box/desk), plus0.1*real language validation CE. No test-family fact(question) is used for epoch selection. Report full generation, not just Y/N; contradictory suffixes remain errors. Evaluate balanced test pairs(shoes/paper/chair), both-case pair accuracy and full open-ended suites. A constant YES or NO has50% decision accuracy and0% both-case pair accuracy and is not evidence of reasoning. This is auxiliary grounding, not a claim of general dialogue success.
