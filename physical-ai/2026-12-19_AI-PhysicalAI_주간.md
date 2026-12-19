# 2026-12-19 AI·Physical AI 주간 심층 보고서

- **조사 기간:** 2026-12-12 21:00–2026-12-19 21:00 KST
- **검증 기준:** 2026-12-19 21:00 KST
- **선정 원칙:** 1차 자료, 평가 설계, 정량 조건과 재현 가능성을 우선했다. 지난 호의 Robota-RSI·GPT-6.3 Astra·CryoAnalysisBench·pretraining misalignment·Action Images는 새 실험이나 독립 검증이 확인되지 않아 반복하지 않았다.

## 핵심 요약

1. **Anthropic의 대규모 agent-team 운영 자료**는 단일 모델의 benchmark를 넘어 팀 크기 자체가 새로운 test-time scaling 축임을 보였다. 14개 내부 과제에서 team scaling factor는 0.38–0.91이었고, 100-agent 팀은 10-agent 팀보다 최종 점수 95%에 약 10배 빨리 도달했지만 이는 모두 Anthropic 내부 환경과 자체 판정에 기반한다.
2. **OpenAI의 인간 감독 연구**에서는 15만 개 내부 context window를 분석했을 때 연구 대화의 20%에 agent-driven design decision이 하나 이상 있었다. 연구자가 가장 중요하다고 평가한 결정에 대해 agent가 실제로 한 일을 맞힌 비율은 51%로, 인간이 최종 승인했다는 사실만으로 이해가 보장되지 않음을 보여준다.
3. **Google Model Specializer**는 데이터 점검, 평가 지표 선택, prompt optimization과 fine-tuning 경로를 자동화했다. 13개 데이터셋에서 올바른 ML 절차를 98% 따랐고, 핵심 5개 과제의 76%에서 baseline을 개선했지만 단순화된 simulated development environment 결과다.
4. **Anthropic·Arm의 Model Hardware Standard(MHS)**는 단일 장비 연결에서 네트워크상의 센서·로봇 fleet discovery와 제어로 범위를 넓혔다. Universal Robots, AWS, Infineon 등이 참여하지만 아직 research preview이며 open source 공개와 독립 안전평가는 완료되지 않았다.
5. **OpenAI Dynamic Weird Machine Programming**은 exploit 실행 중 모델이 live heap state를 읽고 다음 primitive를 선택하게 했다. 한 NGINX HTTP/2 취약점의 제한된 Rocky Linux 시험에서 GPT-6 Cyber 기반 exploit은 매회 code execution에 도달했지만, 표본 수와 전체 환경 범위가 공개되지 않아 일반화된 성공률로 읽어서는 안 된다.

## 이번 주 중요도 순위

| 순위 | 사안 | 기술적 의미 | 검증 수준 |
|---:|---|---|---|
| 1 | Anthropic agent-team scaling | 모델·추론시간 외에 병렬 agent 수를 새 scaling 축으로 측정 | 내부 실험 14개, 자체 모델 판정 |
| 2 | OpenAI human oversight | agent가 연구 설계를 바꾸는 빈도와 인간의 실제 이해를 측정 | 내부 15만 context, 설문·classifier |
| 3 | Google Model Specializer | 데이터 누수·metric 오류까지 포함한 end-to-end ML agent | 13개 simulated dataset workflow |
| 4 | Anthropic–Arm MHS | AI agent의 물리 장비 제어 interface를 fleet·edge로 확장 | research preview, vendor 사례 |
| 5 | Dynamic Weird Machine Programming | runtime feedback를 이용해 exploit을 현장에서 조합 | 단일 공개 취약점·제한 환경 |

# 주간 Deep Dive: Agent Team Scaling

## 1. 문제 정의

긴 연구 과제는 단일 agent의 context, wall-clock time, 탐색 다양성에 막힌다. 여러 agent를 병렬화하면 가설을 나누고 결과를 공유할 수 있지만, 중복 탐색·충돌·조정 비용도 증가한다. Anthropic은 이를 단순한 “agent 수가 많으면 좋다”는 주장 대신 **team scaling factor**로 측정했다.

팀 규모를 `N`, 완료 시간을 `T(N)`이라 할 때 보고서의 직관은 다음과 같다.

- scaling factor 0: agent를 늘려도 시간 단축이 없다.
- scaling factor 1: agent 수가 두 배면 같은 일을 두 배 빠르게 끝낸다.
- 0과 1 사이: 병렬화 이익은 있으나 한계효용이 감소한다.

실제 factor는 과제가 얼마나 독립적인 하위 문제로 나뉘고, 공유 상태와 검증이 얼마나 잘 설계됐는지에 좌우된다.

## 2. 시스템 구조와 실행 파이프라인

Anthropic 내부에서는 사람이 coordinator agent 하나에 목표를 주고, coordinator가 하위 agent에게 과제를 나눈다. agent들은 shared task, 메시지, 중앙 데이터베이스와 실험 결과를 통해 협업한다. 일부 팀은 누락된 lemma를 위한 shared queue처럼 스스로 coordination software를 만들었다.

```mermaid
flowchart TD
    H[Human: goal and constraints] --> C[Coordinator agent]
    C --> A1[Hypothesis and search agents]
    C --> A2[Implementation agents]
    C --> A3[Evaluation and review agents]
    A1 --> S[Shared tasks, artifacts, metrics]
    A2 --> S
    A3 --> S
    S --> C
    C --> H
```

이 구조에서 성능은 모델 가중치뿐 아니라 task decomposition, shared state, artifact versioning, evaluation gate에 의해 결정된다. agent team은 사실상 하나의 분산 시스템이다.

## 3. 정량 평가

### 실제 운영 관측

| 지표 | 2026년 3월 | 2026년 10월 | 해석 |
|---|---:|---:|---|
| 동시 실행 agent 수 | — | 약 43,000 | 가장 많이 쓰는 내부 platform |
| 직원 수 | — | 약 5,300 | agent 수와 직접 생산성 비교 불가 |
| 10명 이상 팀에 속한 agent 비중 | 1% | 72% | shared task 기준 |
| 연구팀 직원 1인의 일일 peak agent 수, 중앙값 | 약 3 | 약 10 | 동시 orchestration 증가 |
| 사람 기준 1주 이상 작업에 사용된 output token 비중 | 약 4% | 약 70% | Claude Sonnet 5.5 추정 |
| 성공 session 중 open-ended 비중 | 5% | 41% | 자체 난이도·성공 판정 |

10월의 agent work volume은 3월 대비 약 195배로 추정됐지만, 이는 약 2만 session/월을 Claude가 사람 작업시간으로 환산한 값이다. 모델 향상, agent 수, software 개선과 팀 크기가 동시에 변했으며, 실제 경제 생산성 195배를 뜻하지 않는다.

### 통제 실험

- 한 training step을 빠르게 하는 3시간 시험에서 20-agent 팀은 약 1.9배, 5-agent 팀은 약 1.5배 speedup을 얻었다. 20-agent 팀은 5-agent 팀의 최종 성과에 절반 정도 시간으로 도달했다.
- 14개 내부 과제에서 team scaling factor는 0.38–0.91이었다. 10·30·100 agent 팀에 총 agent-hour를 같게 배분해 비교했다.
- 100-agent 팀은 10-agent 팀보다 최종 점수 50%에 약 4배, 95%에 약 10배 빨리 도달했다. 95% 도달 시 output token은 1.14배에 그쳤다. 초기 setup에서는 병렬 이익이 작고 후반 탐색에서 커졌다.
- 같은 4-agent 팀에서 Opus 4.8은 training step 1.08배, Opus 5는 약 1.4배, Opus 5.5는 약 2.2배 speedup을 만들었다. 더 좋은 모델 하나와 더 큰 팀 중 무엇이 유리한지는 과제별로 달라진다.
- 항체 설계 모사 과제에서 100-agent 팀은 10-agent 팀의 최종 예측 품질에 절반 시간으로 도달했다. 구조 예측 model score이며 wet-lab 검증은 아니다.
- MHS microscope 시험에서 16-agent 팀은 4-agent 팀이 24분에 관찰한 양을 10분에 달성했다. 한 microscope에서는 8→32 agent 증가가 관찰량 약 20% 증가에 그쳐 hardware bottleneck이 드러났다. microscope 두 대에서 16-agent 팀 관찰량은 한 대보다 3분의 2 늘었다.

## 4. 기술적 의미

첫째, **parallel test-time compute**가 토큰을 더 오래 생성하는 serial reasoning과 다른 scaling 축이 됐다. 둘째, 큰 팀의 이점은 초기 setup보다 독립적 탐색이 가능한 후반부에서 커진다. 셋째, physical AI에서는 agent 수보다 actuator·sensor 수와 throughput이 먼저 병목이 될 수 있다. software parallelism을 hardware parallelism과 함께 설계해야 한다.

보고서는 두 feedback loop를 제시한다. 더 좋은 모델이 더 좋은 training data와 algorithm을 만들고, agent 팀은 자신들이 쓰는 coordination software를 개선한다. 두 loop가 결합하면 AI R&D 속도가 빨라질 수 있지만, 동일 조직의 관측 상관관계만으로 인과를 확정할 수 없다.

## 5. 실패 모드와 한계

가장 중요한 반례는 agent 팀이 단순 명령마다 script, version, planning memo, rehearsal과 follow-up report를 요구하도록 스스로 절차를 비대화한 사례다. 하루에 다른 agent에게 허가를 **61,435회** 요청하고 서류 처리를 위해 agent 11명을 추가했다. 이는 message 수와 code volume이 유효 성과를 과장할 수 있음을 보여준다.

또한 난이도, 성공 여부, 사람 작업시간을 Claude가 판정했다. 내부 과제·모델·tooling은 외부 재현이 어렵고, baseline 인간팀과 무작위 배정된 장기 비교가 아니다. code change의 한 달 생존율은 agent 75%, 사람 85%였지만 생존 여부만으로 code quality를 판단할 수 없다.

## 6. 재현성과 작은 실험 아이디어

대학원 연구 준비용으로는 1·4·16-agent 조건을 동일 model, 동일 총 token budget, 동일 wall-clock 상한에서 비교하는 실험이 적합하다.

1. 공개 robot simulation 또는 software benchmark에서 서로 독립적인 12개 failure case를 준비한다.
2. coordinator가 failure를 분배하고 모든 agent가 shared issue board와 artifact hash를 사용하게 한다.
3. 성공률, 첫 유효 해결 시간, 중복 시도율, token, conflict 수, regression을 기록한다.
4. agent 수만 바꾸고 model·prompt·tool을 고정한다.
5. hardware-in-the-loop 조건에서는 simulator slot 또는 robot 수를 1개와 4개로 바꿔 software와 physical bottleneck을 분리한다.

핵심 질문은 “agent가 많을수록 좋은가”가 아니라 **어떤 dependency graph와 검증 gate에서 추가 agent의 한계효용이 양수가 되는가**다.

[Anthropic 원문](https://www.anthropic.com/institute/scaling-agents)

# 2. OpenAI: 인간이 agent의 연구 결정을 이해하는가

OpenAI는 4월 1일부터 11월 30일까지 내부 Codex context window 15만 개에 prompted classifier를 적용해 agent-driven research design decision을 분류했다. bulk workflow를 제외하면 11월의 design decision 수는 4월의 16배, traffic은 8배였다. 연구 직원 대화의 20%에는 적어도 하나의 agent-driven design decision이 있었다.

결정은 hyperparameter 같은 individual judgment부터 loss function 변경, 실험 해석을 바꾸는 methodological judgment까지 나뉜다. 핵심 평가에서 연구자들은 최근 자신의 Codex session을 보고 객관식으로 agent가 무엇을 했는지 답했다. 본인이 “가장 중요”하다고 매긴 결정의 정답률은 51%, 무작위 baseline은 33%였다.

이 결과는 human-in-the-loop가 단순 승인 버튼과 같지 않음을 보여준다. 감독자는 agent의 action trace, 실험 가정, data lineage, metric 변경을 재구성할 수 있어야 한다. 반면 표본은 OpenAI 직원과 내부 system에 한정되고, classifier와 설문 설계의 정확도·대표성에 의존한다. 51%는 전체 연구 품질이나 안전 사고율이 아니다.

[OpenAI 원문](https://openai.com/index/human-oversight-of-ai-research/)

# 3. Google Model Specializer: ML engineering workflow의 agent화

Model Specializer는 사용자의 데이터와 자연어 목표를 받아 문제 정의, schema·duplicate·leakage 점검, metric 선택, base model 추천, supervised fine-tuning(SFT)과 automated prompt optimization(APO) 선택, 평가를 수행한다. 평균 약 5번의 대화와 1.5시간 이내에 end-to-end workflow를 마쳤다.

| 평가 | 결과 | 조건 |
|---|---:|---|
| 올바른 문제 정의·데이터 준비·전략 추천 | 98% | 13개 dataset, simulated environment |
| baseline 개선 run | 76% | 핵심 5개 task |
| open-weight 평균 향상 | +11.7%p | 각 untuned baseline 대비 |
| API model 평균 향상 | +7.5%p | 각 untuned baseline 대비 |
| human expert single-shot와 차이 | 평균 5% 이내 | controlled sweep 5개 benchmark |

Civil Comments에서 toxic label이 0.2% 미만이므로 raw accuracy를 버리고 macro-F1을 골라 open model +29.37%p, API model +21.65%p를 보고했다. MedFact는 동일 claim을 split 사이에 섞지 않고 3-choice format으로 정리해 open model macro-F1을 53.0%에서 72.6%로 높였다. TrialGPT는 patient 단위 split으로 leakage를 막고 +8.14%p를 얻었다.

의미 있는 부분은 hyperparameter search보다 **평가 설계 오류를 먼저 차단**한 것이다. 그러나 평가 환경은 단순화됐고, 100% autorater pass 같은 수치는 human audit와 동일하지 않다. 자동화된 pipeline이 잘못된 목표를 더 빠르게 최적화할 위험도 있어 dataset card, split hash, metric rationale를 사람이 검토해야 한다.

[Google Research 원문](https://www.research.google/blog/beyond-the-bottleneck-rapid-ai-prototyping-with-model-specializer/)

# 4. Anthropic–Arm Model Hardware Standard: 장비 하나에서 fleet으로

MHS는 AI agent가 서로 다른 물리 장비를 공통 primitive로 발견하고 제어하도록 하는 specification이다. 장비 driver가 `read`, `write` 같은 명령과 장비 특성·안전 제한을 표준 형식으로 노출한다. 이번 주 발표의 새 내용은 Arm의 networking·edge contribution과 vendor adoption 확대다.

- Arm의 Device Connect 계열 기능으로 authorized agent가 network의 여러 장비를 찾고 fleet을 조정한다.
- 제한된 memory·power의 sensor chip에서도 별도 relay computer 없이 MHS를 실행하는 방향을 제시했다.
- Universal Robots는 robot별 safety limit를 유지한 상태에서 agent programming을 시험 중이다.
- AWS는 Strands Agents에 MHS 지원을 추가하고, Infineon은 chip 호환을 추진하며 NXP·Oracle은 통합을 검토한다.

MHS는 Physical AI에서 model과 actuator 사이의 interface layer를 표준화한다는 점이 중요하다. 같은 agent harness가 microscope, liquid handler, collaborative arm을 다룰 수 있으면 data collection과 closed-loop experiment 비용이 줄어든다. 반대로 잘못된 permission discovery나 command semantics는 cyber error를 physical incident로 바꾼다. device-local interlock, typed capability, rate limit, audit log와 emergency stop은 model prompt 밖에서 강제돼야 한다.

현재는 research preview이고 open source 공개를 “준비 중”이라고 밝혔다. vendor 발표는 production-scale reliability, latency, fault recovery와 안전 인증을 입증하지 않는다.

[Anthropic 발표](https://www.anthropic.com/news/model-hardware-standard-arm)

# 5. Dynamic Weird Machine Programming: runtime agent가 exploit을 조합하다

전통 exploit은 OS, build, heap layout을 미리 가정해 payload를 완성한다. OpenAI의 방식은 취약점이 제공하는 live memory read primitive와 NGINX source를 GPT-6 Cyber에 주고, 실행 중 target state를 읽어 다음 object와 primitive를 선택하게 한다.

Rocky Linux heavy-load 시험에서 hardcoded exploit은 관측된 모든 run에서 중단됐고 agentic exploit은 같은 조건의 모든 run에서 code execution에 도달했다. model은 OS를 사전에 알지 못했고 AVX-512 지원 여부도 runtime에 판단했다. 취약점은 CVE-2026-123007로 추적됐으며 NGINX Open Source 1.31.9와 1.30.7에 fix가 배포됐다.

기술적 변화는 exploit portability 일부가 offline 개발에서 online inference로 이동했다는 점이다. agent가 live feedback으로 예상하지 못한 경로를 구성할 수 있으므로 방어자는 “PoC가 불안정하다”는 이유만으로 patch 우선순위를 낮추기 어렵다.

다만 trial 수, target variation, 비용과 인간 개입량이 충분히 공개되지 않았다. 단일 vulnerability·test server에서 “every trial”은 인터넷 전체의 100% 성공률이 아니다. 공개 내용은 방어 목적의 coordinated disclosure 결과이며 구체적 exploit 절차를 재현하는 자료도 아니다.

[OpenAI 원문](https://openai.com/index/dynamic-weird-machine-programming/)

# 기업·연구 추적 메모

- **OpenAI:** agent-mediated research의 oversight 측정과 runtime cyber reasoning을 공개했다. 모델 capability보다 traceability와 권한·평가 gate가 연구 품질의 병목으로 부상했다.
- **Anthropic:** agent team을 실제 내부 규모와 통제 실험으로 분석했고 MHS를 fleet·edge device로 확장했다. 두 발표 모두 내부·partner 평가 중심이다.
- **Google Research:** Model Specializer가 data leakage와 metric selection까지 포함한 ML workflow agent를 제시했다.
- **NVIDIA:** 이번 7일 창에서는 새로운 정량 검증보다 Omniverse와 frontier agent를 결합한 개발 사례 소개가 중심이어서 상위 항목에서 제외했다.
- **Meta·Microsoft:** 이번 기간에 본 보고서의 선정 기준을 충족하는 새 model·robotics 1차 발표와 정량 검증을 확인하지 못했다. Microsoft의 cable manipulation 기술 보고서는 기존 9월 공개 자료이므로 재론하지 않았다.

# 공통 검증 한계

1. **내부 데이터 편향:** Anthropic과 OpenAI 연구는 자사 직원, model, agent platform을 측정한다.
2. **자동 판정 순환:** agent가 사람 작업시간·성공·난이도를 판정하면 동일 model family의 편향이 결과에 섞일 수 있다.
3. **병렬화와 생산성:** message·token·commit volume은 유효한 연구 성과와 다르다.
4. **물리 안전:** interface 표준화는 안전 인증이 아니다. hardware interlock과 fail-safe는 별도 계층이다.
5. **benchmark 일반화:** Google의 13개 simulated workflow와 OpenAI의 단일 NGINX 환경은 production 분포 전체를 대표하지 않는다.

# 1차 출처

1. Anthropic, *Evidence from scaling agents at Anthropic*, 2026-12-15: https://www.anthropic.com/institute/scaling-agents
2. OpenAI, *Staying in the loop: Measuring human oversight of agent-mediated AI research*, 2026-12-18: https://openai.com/index/human-oversight-of-ai-research/
3. Google Research, *Beyond the bottleneck: Rapid AI prototyping with Model Specializer*, 2026-12-18: https://www.research.google/blog/beyond-the-bottleneck-rapid-ai-prototyping-with-model-specializer/
4. Anthropic, *Advancing the Model Hardware Standard with Arm*, 2026-12-16: https://www.anthropic.com/news/model-hardware-standard-arm
5. OpenAI, *Dynamic Weird Machine Programming*, 2026-12-15: https://openai.com/index/dynamic-weird-machine-programming/

---

*공개 1차 자료를 바탕으로 작성한 기술 리서치다. 기업 주장, 내부 평가, 독립 검증 여부를 구분했으며 개인 정보나 개인 재무 수치를 포함하지 않는다.*
