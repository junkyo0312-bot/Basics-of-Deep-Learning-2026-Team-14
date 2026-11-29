"""Validate saved experimental evidence without loading model checkpoints."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/nuwa_experiments'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    expected = {
        'horse': [85.06, 87.02, 83.72, 84.75, 84.46, 84.46],
        'dog': [80.36, 79.81, 65.30, 65.93, 75.15, 75.00],
    }
    labels = ['baseline', 'skp_anchor', 'activation_global',
              'activation_sequential', 'taylor_global', 'taylor_sequential']
    for species, values in expected.items():
        directory = DOC / 'results' / species
        comparison = read(directory/'comparison/comparison.json')
        require(comparison['status']=='complete', species+': incomplete comparison')
        require(comparison['protocol']['split']=='val', species+': expected validation')
        require(read(directory/'matched_conditions.json')['passed'] is True,
                species+': recorded condition checks failed')
        summary = {row['model']:row for row in comparison['summary']}
        models = {row['label']:row for row in comparison['models']}
        recorded_hashes = read(directory/'matched_conditions.json')['checkpoint_sha256']
        for label, ap in zip(labels, values):
            require(round(summary[label]['AP'], 2)==ap, species+': AP differs: '+label)
            if label in recorded_hashes:
                require(models[label]['source_sha256']==recorded_hashes[label],
                        species+': checkpoint reference differs: '+label)
        reports = {label:read(directory/label/'ofp_report.json') for label in labels[2:]}
        reference = reports['activation_global']
        for label, report in reports.items():
            for key in ('source_anchor_sha256','hidden_sizes','attention','target_pruning_rate'):
                require(report[key]==reference[key], species+': structure differs: '+key)
            for key in ('calibration_input_sha256','scoring_model_sha256'):
                value = report['calibration'].get(key, report.get(key))
                require(value is not None and value==reference['calibration'][key],
                        species+': shared calibration/MHA differs: '+key)
            require(report['calibration']['source_split']=='train', species+': non-train calibration')
        for ranking in ('activation','taylor'):
            a,b=(reports[ranking+'_'+mode] for mode in ('global','sequential'))
            require([x['kept_indices'] for x in a['mlp']]==[x['kept_indices'] for x in b['mlp']],
                    species+': selection changed within '+ranking+' compensation pair')
        print(species+': saved AP, structure, calibration, MHA, neuron selection and checkpoint references passed')
    manifest = read(DOC/'DRIVE_SOURCES.json')
    for item in manifest['adaptations']:
        source = DOC/item['source']
        require(hashlib.sha256(source.read_bytes()).hexdigest()==item['source_sha256'],
                'Changed archived source: '+str(source))
        original = ast.parse(source.read_text(encoding='utf-8')).body[:-1]
        adapted = ast.parse((ROOT/item['path']).read_text(encoding='utf-8')).body[1:-2]
        require(ast.dump(ast.Module(body=original,type_ignores=[])) ==
                ast.dump(ast.Module(body=adapted,type_ignores=[])),
                'Scientific implementation differs from archived source: '+item['path'])
    print('All three runnable modules preserve the archived implementation AST.')

if __name__=='__main__':
    main()
