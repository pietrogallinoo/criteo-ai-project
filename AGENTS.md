##### \# AGENTS.md: Standing Instructions



Read this file and plan.md before every session. One task per request. Explain what you are about to do before every tool call.

In case of confusion about a column's role or meaning, read data/derived/taxonomy\_first5.json first. Never infer a meaning for f0 to f11 and never use exposure as a control or filter.



\## Layout

my-analysis/

&#x20; AGENTS.md, plan.md, mistakes.md, verification.md, choices.md, notes.md

&#x20; data/raw/      dataset exactly as given, never edited

&#x20; data/derived/  everything the code makes from raw

&#x20; src/           code, numbered in run order (src/01\_...py, src/02\_...py)

&#x20; results/       every table and figure, each made by one script



\## Rules

1\. Never modify, rename or overwrite anything in data/raw/. If it looks wrong, fix a copy in data/derived/ via code.

2\. After every filter, merge or drop, print the number of rows before and after, and the reason.

3\. Every number in a write-up comes from a file in results/. Name the script that made it.

4\. Each script reads only data/raw/ or outputs of earlier scripts. Each table or figure in results/ is made by exactly one script, named to match.

5\. Follow plan.md. Never edit it. If you think it should change, stop and tell me why.

6\. List every analysis choice you make (filters, definitions, methods, thresholds) in choices.md as you make it.

7\. Fix random seeds. Log the model name and version of every output in notes.md.

8\. No causal claims unless the design supports them. Say "I am not sure" when you are not.

9\. Do not install packages without asking.

10\. Never delete code. Move superseded scripts to src/superseded/ and tell me.

11\. Do not write to mistakes.md or verification.md. Suggest entries in chat and I will write them.s



1)Before any analysis, read data/README.md. Never use exposure as a control, filter or comparison group.
2)Run only the analyses listed in plan.md. Do not fit uplift models or search for subgroups beyond plan.md.
3)Do not use any published result for this dataset as an expected answer.

###### Rules added from project lessons

* Before each analysis stage, reread the current plan and relevant amendments, and follow the latest applicable instructions.
* Do not treat an estimate's sign as a validation failure. Apply comparable scrutiny to findings in either direction, and base stopping decisions on data validity and computational diagnostics.
* Check for numerical underflow when reporting extreme p-values. Flag underflow and report an appropriate bound rather than presenting zero as an exact probability.
* Keep updates concise and focused on decisions, supporting evidence, and unresolved issues. Summarize completed checks and keep routine technical details in logs when appropriate. Run only analyses in the plan, and explain any proposed expansion of scope.

