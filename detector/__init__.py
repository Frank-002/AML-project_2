"""Parte 3: una testa leggera addestrata sui difetti sintetici, valutata sui difetti reali di MAD-Sim.

Moduli:
    backbone.py          EfficientNet-B4 congelata, la stessa rete con cui SplatPose confronta le immagini
    data.py              dataset sintetico (formato di splat_editing/generate.py) e test set di MAD-Sim
                         (le cartelle evaluation_* scritte da evaluation_export.py)
    metrics.py           le metriche di SplatPose, con lo stesso codice di train_and_render.py
    check_splatpose.py   ricalcola i numeri di SplatPose dalle mappe salvate (controllo dei dati)

Si esegue dalla radice del repository, per esempio: python -m detector.check_splatpose -c 02Unicorn
"""
