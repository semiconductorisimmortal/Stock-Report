# AI·Physical AI 주간 심층 보고서 — 2026-12-05

**분석 기간:** 2026-11-28 21:00–2026-12-05 21:00 KST  
**검증 기준:** 논문과 공식 연구 발표를 우선하며, 시뮬레이션·실물 실험·기관 자체 주장·독립 재현을 구분한다.

## 핵심 요약

- **RobotZero는 인간 egocentric 영상만으로 학습한 world model을 다섯 robot embodiment에 별도 미세조정 없이 적용했다.** 표면 법선 기반 Visual Geometry Action과 영상 좌표계의 contact field가 핵심이며, 20개 영상 품질·action-following 조합 중 18개에서 1위를 기록했다. 다만 실행 전 action 계획이 아니라 이미 기록된 미래 motion을 넣어 영상을 재구성한 평가가 중심이다.
- **ADLIB는 humanoid가 매 순간 LLM을 호출하지 않고, 빠른 decision model이 motion을 수정하다 수정 불가능할 때만 language agent를 다시 호출한다.** 15개 simulation task에서 80.7% 성공해 비교 agentic policy의 최고 36.7%를 크게 앞섰지만, 실물 결과는 세 가지 demonstration이며 수작업 motion library에 의존한다.
- **NVIDIA Alpamayo 2 Edge는 자동차용 reasoning VLA를 20억 파라미터 robot navigation model과 공개 SFT·MoE recipe로 확장했다.** 오프로드 60개 simulation scenario를 3 epoch 학습해 minADE를 1.61 m에서 0.53 m로 줄였으나 실제 산업 차량의 폐루프 안전성은 별도 검증이 필요하다.
- **Google DeepMind Antigravity는 과학 문헌 데이터 추출을 출처 bounding box와 함께 검증한다.** 12개 benchmark·1,036개 논문에서 Gemini 4 Carbon 0.65 F1, Neon 0.63 F1을 기록했지만, 최고 성능도 상당한 누락·오류가 남아 expert review를 대체하지 못한다.
- **CellGemma는 cell state와 perturbation을 ‘cell sentence’로 모델링해 differential gene response를 예측한다.** 단일 workstation GPU를 겨냥한 Gemma 4 E4B 기반 공개 모델이며 32개 평가 모두에서 population-average baseline을 넘었다고 보고됐지만, 공식 소개 페이지에는 개별 수치와 wet-lab validation이 충분히 제시되지 않았다.

## 이번 주 중요도 순위

| 순위 | 사안 | 기술적 의미 | 검증 수준 |
|---:|---|---|---|
| 1 | RobotZero | human video에서 embodiment-agnostic action·contact world model로 직접 전이 | 공개 논문, robot 5종·500 trajectory, 저자 평가·offline replay |
| 2 | ADLIB | 느린 reasoning과 빠른 motion adaptation 사이의 event-triggered 계층 | simulation 15과제·150 episode, 실물 demonstration 3종 |
| 3 | Alpamayo 2 Edge for robotics | 자동차 reasoning VLA를 humanoid·AMR·산업차량 navigation으로 확장 | checkpoint·recipe 공개, 주로 simulation 자체 평가 |
| 4 | Antigravity scientific literature | agentic 문헌 추출을 programmatic ground truth와 provenance로 평가 | 12 benchmark·1,036 papers, expert-curated labels |
| 5 | CellGemma | perturbation-aware cellular foundation model을 경량 공개 모델로 배포 | 32 benchmark 자체 평가, wet-lab 검증 제한 |

## 1. RobotZero: 인간을 하나의 embodiment로 취급하는 action-contact world model

### 문제와 기존 접근의 한계

[RobotZero](https://arxiv.org/abs/2612.03019)는 2026년 12월 2일 공개됐다. 기존 robot world model은 joint angle, end-effector pose처럼 특정 기구의 action space와 robot interaction data에 묶인다. 새로운 gripper나 dexterous hand로 옮기려면 action adapter나 robot-specific post-training이 필요하다. 인간 영상은 더 다양하지만 손과 로봇의 관절 구조가 달라 직접 supervision으로 쓰기 어렵다.

RobotZero는 action과 contact를 모두 **관찰 카메라 좌표계의 dense visual field**로 바꾼다.

- **Visual Geometry Action(VGA):** 인간 hand mesh 또는 robot URDF와 joint trajectory를 카메라 좌표계의 surface-normal image로 렌더링한다. Texture나 미래 object state는 포함하지 않는다.
- **Visual Contact Field(VCF):** 어떤 finger index가 접촉했는지가 아니라 object 표면의 접촉 위치를 영상 좌표계에서 표현한다.
- **Camera trajectory:** egocentric camera의 6DoF 움직임을 별도 조건으로 넣어 body motion과 viewpoint motion을 분리한다.

이 공통 interface 덕분에 인간 손도, parallel gripper도, humanoid dexterous hand도 동일한 conditional video prediction 문제로 바뀐다.

### 모델과 학습

Pretrained video diffusion transformer인 Cosmos3-Nano를 HOT3D 인간 egocentric interaction만으로 20,000 step post-training한다. RGB와 VGA는 같은 frozen VAE encoder를 거치며, trainable input projection과 camera token이 DiT sequence에 들어간다. Future RGB에는 rectified-flow prediction loss를, contact readout에는 weighted binary cross-entropy를 사용한다.

```text
L_adapt = L_video + λ_c L_contact
```

VCF는 별도 diffusion token을 추가하지 않고 기존 video-token feature에서 linear head로 읽는다. 학습에는 robot data가 전혀 들어가지 않으며, robot URDF와 candidate motion을 VGA로 바꿔 같은 model에 넣는다.

### 정량 결과와 평가 조건

| 평가 | RobotZero | 비교·조건 | 해석 |
|---|---:|---|---|
| 영상 품질·action following | 20개 dataset-metric pair 중 **18개 1위** | 5 embodiment, 500 robot trajectory | robot-specific update 없이 평가 |
| DROID PSNR / FVD / control IoU | **24.3 / 126 / 0.896** | first real frame + recorded future motion | 영상 fidelity와 입력 motion 일치도 |
| 인간 contact IoU / AUC / onset | **0.406 / 0.983 / 0.915** | HOT3D val + ARCTIC s05 | EgoHOS predicted-video IoU 0.147 |
| HRDexDB Robotiq outcome accuracy | **0.74** | 4초 generated clip, GPT-6 judge | OSCAR 0.72 |
| HRDexDB Inspire outcome accuracy | **0.81** | 동일 protocol | OSCAR 0.79 |
| VGA ablation, gripper control IoU | **0.86** | skeleton 0.74, 3D tracks 0.78 | dense body geometry의 기여 |

논문은 predicted rollout을 GPT-6 judge로 순위화해 RoboCasa365의 recorded candidate 가운데 성공 가능성이 높은 trajectory를 고를 수 있다고 보였다. 그러나 이 실험은 59개 scene group의 이미 실행된 590개 trajectory와 그 **실현된 future body motion**을 사용한다. Nominal command만 보고 실행 전에 실제 실패를 예측한 online planning 결과가 아니다.

### 의미와 한계

가장 중요한 변화는 human video transfer를 latent alignment가 아니라 **실행 가능한 body geometry와 관찰 가능한 contact field**로 정의했다는 점이다. Robot data collection을 줄이고 새 embodiment의 URDF만으로 world model을 query할 가능성을 보여준다.

반면 VGA는 카메라 밖 action을 표현하지 못하고, visible surface normal만으로 force·friction·compliance를 알 수 없다. Generated video의 성공 판단도 GPT-6 judge에 의존하며 실제 robot action selection을 폐루프로 실행하지 않았다. 1.5일·H200 두 장의 post-training 비용은 비교적 작지만, external replication과 real-time planning latency는 아직 보고되지 않았다.

## 2. ADLIB: Humanoid가 ‘언제 다시 생각할지’를 결정한다

[ADLIB](https://arxiv.org/abs/2612.05833)은 느린 language reasoning을 고주파 control loop에서 분리한다. Language agent는 motion library에서 **무엇을 할지** 고르고, non-generative decision model은 RGB-D 장면과 기하 constraint를 보고 **어떻게 수정할지**, 수정으로 해결되지 않을 때 **언제 다시 물을지** 결정한다.

Sprout humanoid의 upper body command는 50 Hz로 실행된다. Decision model은 약 250 ms마다 motion option의 적합도를 판단하고 target이 움직이면 hand path를 silent re-edit한다. Reachability나 obstacle 때문에 더는 맞출 수 없으면 motion을 멈추고 language agent가 walking·kneeling·crawling을 포함한 새 sequence를 고른다. 빠른 target에는 접촉 시점 위치를 예측하는 anticipation mode를 사용한다.

| 방법 | Track | Plan | Fast | 전체 성공률 |
|---|---:|---:|---:|---:|
| ADLIB | 82.5% | 88.0% | 73.3% | **80.7%** |
| AgP+ | 37.5% | 56.0% | 11.7% | 33.3% |
| 비교 agentic policy 최고 | — | — | — | **36.7% 이하** |

15개 task를 10 seed씩 실시간 MuJoCo에서 실행했고 simulation은 inference 동안 멈추지 않았다. 실물 humanoid에서는 흔들리는 줄의 banana 잡기, table 밑을 기어 toy 가져오기, 사람이 든 plate에 bottle 놓기를 시연했다.

핵심은 reasoning budget이 장면 변화 횟수가 아니라 **실제로 새로운 결정을 요구하는 event 수**에 비례한다는 점이다. 다만 motion library는 수작업이고 walking·crawling 자체는 stock policy다. Language-agent 결정은 수초가 걸려 긴 task는 18분이 걸렸고, decision latency 때문에 반응만으로 안정적으로 추적 가능한 속도는 약 5 cm/s였다. 실물 시연에는 반복 trial success rate와 비교군이 없다.

## 3. NVIDIA Alpamayo 2 Edge: 자동차에서 범용 robot navigation으로

NVIDIA는 12월 3일 [Alpamayo 2 Edge for robotics](https://developer.nvidia.com/blog/enable-reasoning-based-robotic-navigation-with-nvidia-alpamayo)를 공개했다. 20억 파라미터 VLA가 최대 네 대의 camera history와 자연어 instruction에서 8개의 `[forward, left, yaw]` waypoint를 출력하고, 별도 whole-body controller가 humanoid motion으로 변환한다. Cosmos 3 Edge backbone과 action expert 구조이며 Jetson Thor real-time deployment를 겨냥한다.

공개 범위는 checkpoint뿐 아니라 Unitree G1 demonstration을 이용한 VLN-CE SFT recipe와, specialized expert를 합치는 post-hoc MoE recipe까지 포함한다.

| 조건 | 결과 | 평가 범위 |
|---|---:|---|
| Quarry zero-shot | minADE@6 **0.335 m**, minFDE@6 **0.828 m** | Isaac Sim, 조명·거리·접근각 변화 |
| Mining SFT | minADE **1.61→0.53 m** | 60 simulation scenario, 3 epoch |
| TartanDrive base→MoE | **2.2296→1.9399 m** | off-road validation |
| On-road base / expert / MoE | **0.7439 / 0.8838 / 0.8347 m** | specialization 후 성능 회복 일부 |

MoE 결과는 specialization이 한 domain을 개선하면서 원래 domain을 손상시키는 문제를 router로 절충한다는 점이 중요하다. 그러나 공개 글의 humanoid benchmark figure는 정확한 수치표를 제공하지 않고, 주요 적응 실험은 simulation이다. Waypoint error가 낮아도 collision·fall·human-aware safety가 보장되는 것은 아니다.

## 4. Google Antigravity: 과학 문헌 에이전트의 출처 검증을 제품 기능으로

Google DeepMind는 12월 1일 [Scientific Literature customizations](https://deepmind.google/blog/scientific-data-curation-citation-verification-with-google-antigravity/)를 공개했다. Agent가 paper 본문·figure·supplement에서 structured data를 추출하고, 각 cell을 source page의 bounding box와 연결한다. 사용자는 표의 값을 누르면 원문 위치로 바로 이동하며, deterministic verification이 추출값과 인용 구간의 일치를 검사한다.

| 모델 | 평균 F1 | 평균 API 비용/논문 | 조건 |
|---|---:|---:|---|
| Gemini 4 Carbon | **0.65** | 약 **$1.05** | 12 expert-curated benchmark |
| Gemini 4 Neon | **0.63** | 약 **$0.38** | 동일 1,036 papers |

평가는 enzyme kinetics, crystal dimension, exoplanet mass, economic elasticity처럼 정답이 있는 quantitative·categorical field를 precision·recall·F1으로 programmatic scoring했다. LLM judge를 쓰지 않은 점과 supplement 누락까지 평가한 점이 강점이다. 한 plant receptor database 사례에서는 1년 걸린 기존 481개 기록에 일주일 이내 410개를 추가했다고 보고했다.

하지만 0.65 F1은 출처가 붙어도 extraction 자체의 오류와 누락이 크다는 뜻이다. 비용은 2026년 12월 1일 공개 API list price 기준이며 harness 비용과 expert verification 시간은 제외됐다. 과학 지식 생성보다 **검증 가능한 evidence assembly**를 빠르게 하는 도구로 보는 편이 정확하다.

## 5. CellGemma: 변화한 gene만 생성하는 cellular foundation model

[CellGemma](https://deepmind.google/models/gemma/cellgemma/)는 Gemma 4 E4B 기반의 공개 biological foundation model이다. Cell의 active gene을 순서 있는 ‘cell sentence’로 표현하고 약 20,000개 human gene에 전용 token을 부여한다. Drug의 molecular structure, gene·cytokine target의 local protein network를 함께 조건으로 넣어 새로운 perturbation의 response를 예측한다.

기존 모델이 변하지 않는 수천 gene과 generic stress response를 모두 맞추느라 capacity를 쓰는 대신, CellGemma는 population-average response에서 실제로 증가·감소한 differential gene list에 집중한다. Google DeepMind는 32개 benchmark evaluation 모두에서 population-average baseline을 넘은 유일한 model이라고 보고했다. Model과 Colab을 공개했고 single modern workstation GPU에서 대규모 virtual screening이 가능하다고 설명했다.

기술적 의미는 language-model tokenization을 그대로 쓰지 않고 gene identity를 보존하며, perturbation의 chemical·network context까지 결합했다는 데 있다. 그러나 공개 페이지에는 32개 task별 effect size·confidence interval·strong specialist baseline과 wet-lab prospective validation이 충분히 제시되지 않았다. ‘암 치료 후보를 발견했다’기보다 candidate prioritization model로 평가해야 한다.

## 주간 Deep Dive — RobotZero의 표현, 학습, 평가를 분해한다

### 전체 파이프라인

```mermaid
flowchart TD
    A[HOT3D 인간 egocentric video] --> B[Hand mesh·camera pose]
    B --> C[VGA action·VCF contact label]
    C --> D[Cosmos3-Nano post-training]
    E[Robot URDF·candidate motion] --> F[Robot VGA]
    F --> D
    D --> G[Future RGB·contact prediction]
    G --> H[Outcome judge·offline ranking]
```

### 왜 surface normal인가

Joint vector는 embodiment마다 차원이 다르고, 2D skeleton은 link 굵기·접촉 면적을 잃는다. VGA는 URDF나 hand mesh의 surface normal을 camera image에 투영해 **어디를 어떤 방향의 표면이 지나가는지**를 dense하게 보여준다. Gripper와 hand의 구조가 달라도 RGB와 같은 spatial grid 위에서 비교할 수 있다. Ablation에서 gripper control IoU는 skeleton 0.74, 3D tracks 0.78, VGA 0.86이었다.

### Loss와 contact readout

Future video는 rectified-flow objective로 denoise하고, 같은 DiT video token에서 contact probability를 linear readout한다. Weighted BCE는 contact pixel이 배경보다 매우 적은 class imbalance를 보정한다. 별도 contact token이나 historical contact input이 없으므로 contact 성능은 video representation에 interaction cue가 실제로 들어 있다는 증거다. 다만 force의 크기나 slip direction은 label에 없다.

### 평가에서 분리해서 읽어야 할 것

1. **Video fidelity:** PSNR·LPIPS·FVD는 영상이 참조와 닮았는지 본다.
2. **Action following:** rendered robot mask와 generated robot mask의 IoU를 본다.
3. **Contact:** 위치 IoU, framewise AUC, onset 0.5초 이내 비율을 본다.
4. **Outcome:** VLM이 generated clip에서 성공·실패를 구분하는지 본다.
5. **Policy utility:** 이미 기록된 여러 trajectory를 generated outcome으로 offline rerank한다.

마지막 단계는 online model-predictive control과 다르다. 실행 후 얻어진 정확한 future body motion을 조건으로 사용하므로, nominal command와 실제 motion 사이의 controller error를 예측하지 않는다. 후속 연구는 proposed action만으로 future VGA를 구성하고 실제 robot에서 선택 결과를 실행해야 한다.

### 재현성과 실제 적용 제약

- **공개성:** 논문·project page와 pretrained Cosmos 계열 backbone을 확인할 수 있다.
- **학습 비용:** 20,000 step, H200 두 장, 약 1.5일로 보고됐다.
- **데이터:** 인간 HOT3D만 training하고 robot 500 trajectory는 evaluation에만 사용했다.
- **센서 가정:** calibrated camera, URDF·kinematics, 미래 candidate motion이 필요하다.
- **물리 한계:** occlusion, camera 밖 action, force·friction·deformable dynamics가 표현에 약하다.
- **검증 한계:** 외부 재현과 online closed-loop selection이 없다.

### 대학원·연구 준비용 작은 재현 실험

공개 tabletop video와 간단한 2-link arm simulator로 세 action condition을 비교한다.

1. joint angle sequence,
2. projected 2D skeleton,
3. surface-normal image.

같은 작은 video predictor에 각 condition을 넣고 object 위치가 바뀌는 2초 clip을 예측한다. Train에는 한 link 길이만 쓰고 test에서 link 길이·camera angle을 바꾼다. Video LPIPS와 robot-mask IoU 외에 contact onset error를 직접 측정한다. Surface normal이 geometry shift에서만 우세한지, texture shift에서도 우세한지 분리하면 representation의 기여를 작게 재현할 수 있다.

## 후속 연구 질문

1. VGA에 depth·signed distance·force estimate를 더하면 contact와 deformable-object prediction이 개선되는가?
2. RobotZero가 nominal action만 보고 online candidate를 선택해 실제 closed-loop success를 높일 수 있는가?
3. ADLIB의 decision model이 수작업 motion library 밖의 whole-body motion도 안전하게 수정할 수 있는가?
4. Alpamayo의 MoE router가 unseen terrain과 embodiment shift에서도 specialist regression을 억제하는가?
5. Antigravity의 provenance가 잘못된 source span을 정확히 인용하는 ‘faithful but wrong’ 오류를 얼마나 줄이는가?
6. CellGemma의 32개 benchmark 이득이 prospective wet-lab perturbation에서도 유지되는가?

## 기업별 추적 메모

- **Google DeepMind:** Antigravity와 CellGemma 모두 ‘범용 model + domain-specific representation·verification’ 조합을 강화했다. 각 결과는 자체 benchmark이며 external validation을 추적해야 한다.
- **NVIDIA:** Alpamayo를 자동차에서 humanoid·AMR·산업차량으로 넓히고 checkpoint와 adaptation recipe를 공개했다. 실물 폐루프 수치가 다음 검증 지점이다.
- **OpenAI·Anthropic·Meta·Microsoft:** 이번 분석 기간에 이전 보고서를 갱신할 만큼 새로운 1차 정량 결과와 평가 조건을 함께 갖춘 발표는 선정하지 않았다.

## 출처

1. Wu et al., [RobotZero: Learning Embodiment-Agnostic Action-Contact World Modeling from Human Videos](https://arxiv.org/abs/2612.03019), 2026-12-02.
2. Kim et al., [ADLIB: Agentic Motion Adaptation on Demand for Humanoid Loco-Manipulation with Improvised Behaviors](https://arxiv.org/abs/2612.05833), 2026-12-03.
3. NVIDIA, [Enable Reasoning-Based Robotic Navigation with NVIDIA Alpamayo](https://developer.nvidia.com/blog/enable-reasoning-based-robotic-navigation-with-nvidia-alpamayo), 2026-12-03.
4. Google DeepMind, [Accurate scientific data curation and citation verification with Google Antigravity](https://deepmind.google/blog/scientific-data-curation-citation-verification-with-google-antigravity/), 2026-12-01.
5. Google DeepMind, [CellGemma](https://deepmind.google/models/gemma/cellgemma/), 2026-12.

---

*공개 1차 자료를 바탕으로 작성한 기술 브리핑이다. 성능 수치는 평가 조건과 저자 자체 검증 여부를 함께 읽어야 하며, 개인 계좌·자산·거래 정보는 포함하지 않는다.*
