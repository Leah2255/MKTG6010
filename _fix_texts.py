import json

# Update Notebook
with open('output/project_1_q1_loyalty_classification.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'markdown':
        src = ''.join(cell['source'])
        src = src.replace('"I am a committed supporter of the Swans"', '"My support for the Swans is greater than for any other team in any sport"')
        src = src.replace('"I often talk to other people about the Swans"', '"I would prefer to be a spectator at a Swans game than at any other kind of sporting event"')
        src = src.replace('"When someone criticizes the Swans, it feels like a personal insult"', '"When my Swans membership renewal comes, I do not have to consider whether or not to renew; renewal is automatic"')
        cell['source'] = [src]
    elif cell['cell_type'] == 'code':
        src = ''.join(cell['source'])
        src = src.replace('"I am a committed supporter of the Swans"', '"My support for the Swans is greater than for any other team in any sport"')
        src = src.replace('"I often talk to other people about the Swans"', '"I would prefer to be a spectator at a Swans game than at any other kind of sporting event"')
        src = src.replace('"When someone criticizes the Swans, it feels like a personal insult"', '"When my Swans membership renewal comes, I do not have to consider whether or not to renew; renewal is automatic"')
        cell['source'] = [src]

with open('output/project_1_q1_loyalty_classification.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

# Update Report
with open('output/project_1_q1_report.md', 'r', encoding='utf-8') as f:
    report = f.read()

report = report.replace('"I am a committed supporter of the Swans"', '"My support for the Swans is greater than for any other team in any sport."')
report = report.replace('"I often talk to other people about the Swans"', '"I would prefer to be a spectator at a Swans game than at any other kind of sporting event."')
report = report.replace('"When someone criticizes the Swans, it feels like a personal insult"', '"When my Swans membership renewal comes, I do not have to consider whether or not to renew; renewal is automatic."')

with open('output/project_1_q1_report.md', 'w', encoding='utf-8') as f:
    f.write(report)

print("Texts updated successfully in both the notebook and the report.")
