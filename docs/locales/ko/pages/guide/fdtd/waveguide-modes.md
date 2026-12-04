# 도파관 모드

`fdtd.solve_modes`는 **실행이 쓰는 그 격자 위에서** 단면의 도파 모드를 찾습니다.
`fdtd.prepare`와 똑같이 문제를 준비하고, 시간 전진이 면 위에서 곱하는 유전율과
투자율을 읽어, 이산 갱신식 자체의 고유값 문제를 풉니다. 그래서 돌려준 모드는
연속계가 아니라 실행의 모드입니다. 실행 안에서 출발시키면 반올림 수준까지 자기
자신으로 남고, 연속계 모드와의 차이는 격자의 이산화 오차입니다.

```python
from wavebit import Material, Units, fdtd

problem = fdtd.Problem(units=Units(length='um'), scene=fdtd.Scene(
    domain=fdtd.Domain(size=(3., 3., 0.4)),
    boundaries=fdtd.Boundaries(x=fdtd.PEC(), y=fdtd.PEC(), z=fdtd.Periodic()),
    structures=(fdtd.Structure('core', shape=fdtd.SnappedBox(size=(1., .5, 10.)),
                               material=Material(epsilon=4.)),)))
numerics = fdtd.Numerics(grid=fdtd.UniformGrid(spacing=.05), duration=fdtd.Duration(steps=1))
modes = fdtd.solve_modes(problem, numerics=numerics, plane=fdtd.Plane(z=0.),
                         wavelength=1.0, count=2)
modes[0].effective_index        # beta c / omega on the grid's own dispersion
modes[0].E['Ex'], modes[0].H['Hy']   # V/m and A/m on each component's Yee points
modes.axes, modes.coordinates['Ex']  # ('y', 'x') and the coordinates of those points
```

## 입력

- `problem`, `numerics`: 실행과 같은 선언. 장면과 격자만 쓰고 광원·측정기는 무시합니다.
  시간 간격은 중요합니다. leapfrog의 `Omega = (2/dt) sin(omega dt/2)`가 `omega`를
  대신합니다.
- `plane`: 전파 축에 수직인 `fdtd.Plane`. 위치는 가장 가까운 노드 면으로 맞춰지며, 그
  면은 축을 따라 매질이 균일한 물리 영역 안에 있어야 합니다(양쪽 한 층씩 비교).
  가로 범위를 주지 않으면 창은 물리 단면 전체입니다. 범위(`fdtd.Plane(z=0., x=(-1., 1.))`)는
  노드 면으로 맞춰지고 그 자리를 벽으로 닫습니다.
- `wavelength`: `Problem.units` 단위의 진공 파장.
- `count`: 유효 굴절률이 큰 순서로 몇 개의 모드를 받을지. 갇힌 모드가 요청보다 적으면
  찾은 개수를 알려 주며 거부합니다(`mode.count`).
- `backend`: 돌려줄 배열의 종류 `'numpy'`, `'jax'`, `'torch'`. 고유값 계산은 백엔드와
  상관없이 호스트(SciPy)에서 한 번 실행하므로 세 경우 모두 비트까지 같은 값을 돌려줍니다.

## 출력

`WaveguideModes`는 모드들(`modes[0]`이 굴절률이 가장 큼), 면의 `axis`와 맞춰진
`position`, `wavelength`, 저장 순서로 된 두 배열 축 `axes`(z 면이면 `('y', 'x')`),
각 성분의 `coordinates`를 담습니다. 각 `WaveguideMode`에는 다음이 있습니다.

- `effective_index`: `beta c / omega`. `beta`는 격자 자체의 분산
  `q = (2/dx) sin(beta dx/2)`에서 구하며, `beta_per_meter`는 rad/m 단위의 `beta`입니다.
- `E`, `H`: 성분 자기 Yee 점 위의 V/m, A/m 복소 배열. 가로 성분은 실수, 세로 성분은
  허수입니다. `exp(-i omega t)` 실행의 페이저이며, 각 성분은 자기 시각과 자기 위치
  기준입니다. E는 노드 면, 축을 따라 반 칸 떨어진 H 성분은 그 반 칸 면 기준입니다.
- `polarization`: 가로 전기 에너지 중 각 가로 축 방향의 몫(x 방향 편광 모드면
  `{'x': 0.98, 'y': 0.02}`).
- `power_watts`: 1. `FluxMonitor`가 그 모드에 대해 잴 플럭스(노드 면의 E와 두 H 반 칸
  면의 평균)를 `+axis` 방향 1 W로 정규화합니다(`InvariantAxis` 하나면 W/m, 둘이면 W/m²).

모드들은 창 위에서 켤레 없는 교차곱으로 직교합니다. 굴절률이 다른 두 모드는 격자
위에서 정확히 `sum (E_u H_v - E_v H_u) dA = 0`입니다. 겹친 쌍(정사각 도파관의 두 편광)은
이미 직교화해서 돌려줍니다.

## 가로 면

| 면 | 처리 |
| --- | --- |
| `PEC`, `PMC` | 커널 자체의 벽, 커널이 두는 자리(PMC 벽은 아래쪽 면에서 반 칸 바깥). |
| `Periodic` | 창이 축 전체를 덮으면 주기 조건. |
| `Open` | 물리 영역 가장자리에서 한 칸 안쪽의 벽(창의 가장자리 노드가 벽이며, 창 위의 플럭스 면은 흡수층을 읽으면 안 됨). 가장 바깥 칸에서의 가로 E가 최고값의 1e-3 이하인 모드만 받습니다. 누설 모드, 차단에 가까운 모드, 잘린 상자의 모드는 받지 않습니다. |
| `InvariantAxis` | `k = 0`일 때 1차원(평판) 극한. |
| `Bloch`, `MirrorSymmetry`, `k != 0`인 `InvariantAxis` | 거부(`mode.boundary`). |

## 거부하는 것

각 거부는 코드를 지닌 구조화된 오류입니다.

- `mode.material`: 창 안의 전도성·분산 매질, 또는 장면 어딘가의 결합 스무딩(constitutive)
  재료나 `discretization='stencil'`. 칸 맞춤 물체(`SnappedBox`, `SnappedSlab`)와 돌리지
  않은 스무딩 `Box` 면은 대각 매질로 낮춰지므로 받습니다. `Cylinder`, `Prism`, `Sphere`,
  돌린 `Box`는 성분을 결합하므로 받지 않습니다.
- `mode.nonuniform`: 면에서 축을 따라 매질이 바뀜.
- `mode.traced`: 재료·파장·범위 지정 기하 안의 JAX tracer나 기울기를 지닌 Torch 텐서.
  모드 계산은 미분하지 않으니 구체값으로 푸세요.
- `mode.outside_domain`, `mode.plane`: 물리 영역 밖의 면, `InvariantAxis`를 가로지르는 면,
  비었거나 밖으로 나간 범위.
- `mode.count`, `mode.convergence`: 요청보다 적은 갇힌 모드, 잔차가 1e-8을 넘는 고유쌍.

## 실행에서 모드 재기: `ModeMonitor`

다음은 곧은 유전체 슬래브에 기본 모드를 내보내는 독립 실행 가능한 CPU 예제입니다.
z = -1 µm의 광원과 z = 0.5 µm의 측정기는 영역 안에 있습니다(z 범위는 -2부터 2 µm).
코어는 양쪽 z 흡수층을 지나 이어집니다. y축은 불변이므로 스펙트럼 에너지는 y축 미터당
값이며, 단위는 J/(Hz·m)입니다.

```python
from wavebit import Material, Units, fdtd

problem = fdtd.Problem(
    units=Units(length='um'),
    scene=fdtd.Scene(
        domain=fdtd.Domain(size=(5., .05, 4.)),
        background=Material(epsilon=2.085136),
        boundaries=fdtd.Boundaries(
            x=fdtd.Open(), y=fdtd.InvariantAxis(), z=fdtd.Open()),
        structures=(fdtd.Structure(
            'core', shape=fdtd.SnappedSlab(x=(-.75, .75)),
            material=Material(epsilon=4.), continuation=('z-', 'z+')),)),
    sources=(fdtd.ModeSource(
        'src', plane=fdtd.Plane(z=-1.), direction='+z', mode=0,
        pulse=fdtd.GaussianPulse(wavelength=1.55, frequency_sigma_hz=1.5e13)),),
    outputs=fdtd.Outputs(monitors=(fdtd.ModeMonitor(
        'out', plane=fdtd.Plane(z=.5), wavelengths=(1.55,), source='src'),)),
)
numerics = fdtd.Numerics(
    grid=fdtd.UniformGrid(spacing=.05),
    duration=fdtd.Duration(periods=50, source='src'),
)
assert fdtd.check(problem, numerics=numerics).ok
result = fdtd.run(problem, numerics=numerics)
spectrum = result['out']
print(spectrum.forward_energy)  # (wavelengths, modes), J/(Hz*m)
print(spectrum.forward_energy[:, 0] / spectrum.injected_energy)  # transmission near 1
```

이 투과율은 곧은 이산 도파관에 대한 검사입니다. 필요한 형상과 관측량에 대해 격자 간격,
흡수층 두께와 실행 시간을 바꾸어 수렴을 확인하세요.

측정기는 각 파장에서 `solve_modes`와 똑같이 면의 모드를 풀고, 실행의 푸리에 변환 장을 그
모드들에 사영합니다. 노드 면의 E와 두 H 반 칸 면의 평균을 짝짓는데, `FluxMonitor`와 같은
방식입니다. 모드들이 격자 위에서 정확히 직교하므로, 사영은 다른 모드(소멸파 모드 포함)의
섞임 없이 각 모드와 각 방향을 나눕니다. `forward_energy`와 `backward_energy`는 면의 `+`·`-`
법선 쪽으로 나르는 양측 펄스 스펙트럼 에너지이며 단위는 `FluxMonitor.spectral_energy`와
같습니다. 사영한 모드들만으로 이루어진 장이라면 모드에 대한
`sum(forward_energy - backward_energy)`가 플럭스입니다. 투과율은 기준 실행의 같은 양(모드
광원이 있으면 그 주입 스펙트럼)으로 나누어 얻습니다.

면은 도파관의 균일한 구간을 가로질러야 하며, 창·면·거부는 `solve_modes`와 같습니다. 면에
닿는 구조는 구체값이어야 합니다. 다른 구조는 추적된 값을 지닐 수 있으므로, 예를 들어 광원과
측정기 사이의 산란체를 통해 에너지를 미분할 수 있습니다(중앙 차분과의 비교는
[검증 기록](../../validation/fdtd/fdtd-waveguide-modes.md)). `Open` 면을 가로지르면 창은 측정기와
`solve_modes` 모두 물리 가장자리에서 한 칸 안쪽에서 멈추고, 측정기는 흡수층 칸을 읽지 않습니다.

`Open` 면 밖으로 빠져나가는 도파관은 그 면을 지나 이어지는 셀 맞춤 코어로 씁니다:
`fdtd.Structure('core', shape=fdtd.SnappedBox(size=(1., .5, 10.)), material=...,
continuation=('z-', 'z+'))`, 또는 슬래브가 뻗어 있는 축의 면을 지정한 `SnappedSlab`입니다. 그러면
도파 모드는 끝면을 만나지 않고 흡수층에 들어갑니다. 측정한 반사는
[검증 기록](../../validation/fdtd/fdtd-waveguide-through-pml.md)에 있습니다. 스무딩 코어는 `Open`
면에서 거절됩니다.

## 모드 내보내기: `ModeSource`

위의 실행 가능한 예제는 0번 모드를 +z 방향으로 내보내고, 측정기에 `source='src'`를
지정하여 광원이 주입한 스펙트럼도 기록합니다.

`ModeSource`는 펄스 중심 파장에서 `plane` 위에 푼 `solve_modes`의 `mode`번 모드를
`direction`(면 법선의 `'+'` 또는 `'-'`) 쪽으로 내보냅니다. 면의 창, 경계면, 거부는
`solve_modes`와 같습니다. `amplitude`의 단위는 와트의 제곱근입니다(불변 축이 있으면 그 축
미터당). 진폭 `A`인 연속파는 `A**2` 와트를 나릅니다. `phase`는 라디안이고 `delay_seconds`는
펄스를 늦춥니다.

면은 입사장이 모드인, 한쪽만 있는 전체장/산란장(TFSF) 시트입니다. 펄스 중심 파장에서는 정확히
그 모드를, 정확히 한쪽으로만 내보냅니다. 대역의 다른 파장에서는 쓰는 단면과 반 칸 위상이 중심
파장의 것이어서 반대쪽으로도 모드를 조금 내보냅니다. 두 부분 모두 격자에 대해 정확히 알려져
있습니다. `source=`를 준 `ModeMonitor`가 이를 `injected`(광원 방향)와 `leakage`(반대 방향)로,
광원 면에서 광원 모드의 복소 진폭으로 보고하며 `injected_energy`와 `leakage_energy`도 줍니다.
측정기의 `forward_energy`를 `injected_energy`로 나누면 투과율이 됩니다. 기준 실행은 필요
없습니다.

중심 파장에서는 도파관의 다른 모드를 내보내지 않습니다. 중심에서 벗어나면 단면이 같은 대칭의
다른 모드에 조금 투영되며, 여러 모드를 읽는 측정기에 나타납니다. 시트에서 한 칸 안쪽의
측정기는 거부됩니다(`monitor.source_sheet`). 거기서는 장이 불연속입니다. 광원 면에 닿는 구조는
구체값이어야 합니다. 광원의 `amplitude`, `phase`, `delay_seconds`와 다른 곳의 구조는 추적된
값을 지닐 수 있습니다. 펄스 파장은 안 됩니다. 모드를 그 파장에서 풀기 때문입니다.

## 기울기와 메모리

JAX와 Torch 백엔드에서 광원의 `amplitude`, `phase`, `delay_seconds`나 광원 면에서 떨어진
추적된 구조에 대한 실행의 미분은 실행 전체의 역방향 미분으로 구합니다
({ref}`실행 미분하기 <fdtd-model-differentiating>` 참고). 기본 설정에서 역방향 미분은 모든 시간
스텝을 저장하므로 메모리가 스텝 수에 따라 늘어납니다. CPU의 JAX 백엔드에서는 검증 설정만큼 긴
실행(약 1만 2천 스텝)이 메모리에 들어가지 않았습니다. 긴 실행에는 `Numerics(checkpoint_steps=K)`를
설정하세요. `K` 스텝 구간을 저장하지 않고 다시 계산하며, CPU의 JAX와 Torch에서 쓸 수
있습니다. `K**L` 스텝 실행은 약 `L * K`개 상태만 저장합니다. 고정 `Duration`이 필요하며
`DecayStop`과는 함께 쓸 수 없습니다. 구간 일정과 측정한 메모리는
[체크포인트 기록](../../validation/fdtd/checkpointing.md)에 있고, 이를 거쳐도 이 광원의 미분은
일반 실행의 값과 1e-12까지 같습니다([검증 기록](../../validation/fdtd/fdtd-mode-source.md)).

`ModeSource`나 `ModeMonitor`를 사용하는 실행에는 CPU가 필요합니다. 별도의
[Torch CUDA 경로](../../validation/fdtd/general-cuda.md)는 허용된 광원과 관측 범위 안에서만
체크포인팅을 지원하며, 이 모드 광원과 측정기는 허용하지 않습니다.

## 정확도

등록한 검사와 측정 결과는 [검증 기록](../../validation/fdtd/fdtd-waveguide-modes.md)에
있습니다. 요약하면, 균일 매질은 자기 굴절률과 Yee 분산의 닫힌 식을 1e-12까지 주고,
속이 빈 금속 도파관은 이산 닫힌 식을 1e-12 정도까지 줍니다. 대칭 평판은 정확한 TE·TM
분산에 2차로 수렴하고, 출판된 유전체 모서리 기준값에도 2차로 다가가며, 풀어낸 모드를
실행에서 출발시키면 반올림 수준까지 자기 자신으로 남습니다. 유한 격자에서의 유효
굴절률은 그 격자의 값이므로, 다른 FDTD 결과처럼 간격을 줄여 수렴을 확인하세요.
