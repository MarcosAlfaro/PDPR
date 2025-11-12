# quiero que llames a la función compare_lf_baseline_results del archivo tests.py desde este archivo compare_performance.py
# debes mostrar los resultados por pantalla para cada entorno y secuencia
from tests import compare_lf_baseline_results
from utils.functions import get_cond_ilum

"""COLD"""

"""
envs = ["FR_A", "FR_B", "SA_A", "SA_B"]

if __name__ == "__main__":
   for env in envs:
       for ilum in get_cond_ilum(env):
           print(f"Resultados para {env} - {ilum}:")
           results = compare_lf_baseline_results(env, ilum)
           print(f"  Ambos correctos: {results['both_correct']}")
           print(f"  Solo Late Fusion correcto: {results['only_lf_correct']}")
           print(f"  Solo Baseline correcto: {results['only_baseline_correct']}")
           print(f"  Ambos incorrectos: {results['both_incorrect']}")"""

"""360LOC"""

_360loc_envs = ["atrium", "concourse", "hall", "piatrium"]
_360Loc_condIlum = [["daytime1", "daytime2", "nighttime1", "nighttime2"],
                     ["daytime0", "daytime2", "nighttime0"],
                     ["daytime1", "daytime2", "nighttime1", "nighttime2"],
                    ["daytime0", "daytime1", "nighttime0"]]

if __name__ == "__main__":
   for env in _360loc_envs:
       for ilum in _360Loc_condIlum[_360loc_envs.index(env)]:
           print(f"Resultados para {env} - {ilum}:")
           results = compare_lf_baseline_results(env, ilum)
           #print(f"  Ambos correctos: {results['both_correct']}")
           #print(f"  Solo Late Fusion correcto: {results['only_lf_correct']}")
           #print(f"  Solo Baseline correcto: {results['only_baseline_correct']}")
           #print(f"  Ambos incorrectos: {results['both_incorrect']}")