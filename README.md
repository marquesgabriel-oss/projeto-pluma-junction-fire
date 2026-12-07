# Detecção e análise de pluma de fumaça: Junction Fire (San Diego, 29/06/2026)

Projeto final de **Modelagem Computacional** (UNIFESP, Profa. Raquel Lobosco).

Pipeline reprodutível que, a partir só de imagens de câmera:

1. **detecta** a pluma com **YOLO** (YOLO26n treinado para a classe "pluma");
2. **segmenta** a forma com **SAM 2.1**, usando as caixas do YOLO como comando;
3. **mede atributos aparentes** em pixels: área, largura, altura, razão L/A, centroide, orientação e fração da imagem;
4. **acompanha a pluma no tempo**: Δc = c(t+1) − c(t), registrando os minutos sem detecção;
5. **compara o deslocamento aparente com o vento ERA5** (u, v, temperatura), lembrando que compatibilidade não é causalidade;
6. **avalia a super-resolução**, com e sem, nas mesmas imagens;
7. **compara com a pluma gaussiana** teórica;
8. registra tudo para **reprodutibilidade**: sementes, versões, divisão por sequência, pesos e previsões.

![Detecções corretas do YOLO nas 6 câmeras](resultados/run_20261207T2000Z/fig_tp.png)

## Como rodar

1. Abra [`notebook/projeto_pluma_junction_fire.ipynb`](notebook/projeto_pluma_junction_fire.ipynb) no Google Colab (Arquivo → Fazer upload de notebook).
2. Ambiente de execução → Alterar o tipo de ambiente de execução → **T4 GPU**.
3. **Executar tudo.** O notebook baixa sozinho os dados públicos. No modo `rapido` (padrão), leva cerca de 35 a 45 minutos.

Opções principais na célula `CFG`:
- `MODO`: `'rapido'` (2.500 imagens, até 18 min de treino) ou `'completo'`;
- `DETECTOR_ANALISE` (seção 4.2): `'treinado'` usa o nosso YOLO26n; `'pyronear'` usa o modelo pronto do Pyronear;
- `RUN_CDS` (seção 8): baixa o ERA5 direto do Copernicus CDS. Precisa de um token no Secret `CDS_KEY` do Colab. Com `False`, usa o ERA5 pelo Open-Meteo.

## Dados

| Papel | Fonte | Detalhes |
|---|---|---|
| Treino e validação | [Pyro-SDIS](https://huggingface.co/datasets/pyronear/pyro-sdis) (Pyronear, Apache-2.0) | ≈ 12,4 mil imagens de câmeras de vigilância com caixas de fumaça; 1.634 sem fumaça |
| Teste | [HPWREN FIgLib](https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/), evento `20260629_JunctionFire` | 6 câmeras, 476 imagens, 1 por minuto, 3072 × 2048 px |
| Incêndio | CAL FIRE | 33,1907° N, 116,7037° O; início 00:10 UTC de 30/06/2026; 8,1 acres |
| Vento | ERA5 (Open-Meteo, `models=era5`) | célula 33,25° N 116,75° O; u e v a 10 m e 100 m; temperatura; umidade |

**Sem vídeo próprio.** O escopo pede um vídeo gravado pelo aluno. Como não foi possível registrar uma pluma, usei dados públicos e documentados. No FIgLib, o nome de cada arquivo diz quantos segundos faltam ou passaram desde a fumaça visível. Com isso, cada imagem tem um rótulo de verdade (com ou sem fumaça), sem anotação manual.

**Divisão por sequência.** Treino e validação foram separados com `GroupShuffleSplit` por câmera do Pyro-SDIS. O teste é um incêndio inteiro, com câmeras que o modelo nunca viu.

| Câmera | Local | Direção até o fogo | Distância |
|---|---|---|---|
| mg | Mesa Grande | 88° | 5,3 km |
| bm | Big Black Mountain | 71° | 10,3 km |
| vo | Volcan Mountain | 306° | 10,0 km |
| hp | High Point, Palomar | 147° | 22,8 km |

## Pipeline

```mermaid
flowchart LR
    A[1. Pyro-SDIS<br>imagens rotuladas] --> B[2. Treino YOLO26n]
    C[3. Junction Fire<br>476 imagens] --> D[4. Detecção YOLO]
    B --> D
    D --> E[5. SAM 2.1<br>máscara]
    E --> F[6. Atributos em px]
    F --> I[9. Δc no tempo]
    H[8. Vento ERA5] --> I
    D --> G[7. Super-resolução<br>com × sem]
    J[10. Pluma gaussiana] -.-> F
```

## Resultados

O notebook foi rodado duas vezes com a mesma configuração e a mesma semente (modo rápido, GPU Tesla T4). A **execução final** é a [`run_20261207T2000Z`](resultados/run_20261207T2000Z/). A primeira, [`run_20261207T1828Z`](resultados/run_20261207T1828Z/), fica guardada para mostrar a variação entre execuções. Cada pasta tem um `registro_experimento.json` com a configuração, as versões e as métricas.

### Treino (validação no Pyro-SDIS)

| Execução | mAP50 | mAP50-95 | Precisão | Recall |
|---|---|---|---|---|
| Final (`2000Z`) | 0,39 | 0,15 | 0,55 | 0,40 |
| Primeira (`1828Z`) | 0,39 | 0,16 | 0,55 | 0,39 |

### Detecção no Junction Fire (imagem por imagem)

| Métrica | Nosso YOLO, execução final | Nosso YOLO, primeira execução | Modelo pronto Pyronear |
|---|---|---|---|
| Recall depois da fumaça | 64,1 % | 12,8 % | 69,2 % |
| Falsos positivos antes da fumaça | 55,4 % | 13,2 % | 14,5 % |
| Primeira detecção (melhor câmera) | 1,0 min | 1,95 min | 0,3 min |
| Câmeras com detecção correta | 6 de 6 | 3 de 6 | 6 de 6 |

A validação deu praticamente igual nas duas execuções, mas no incêndio o comportamento mudou muito. O motivo provável é o treino com limite de tempo (`TIME_H`): o número de épocas depende da velocidade da GPU naquele momento. **Para repetir o resultado exatamente, é melhor fixar o número de épocas.**

![Detecções corretas nas 6 câmeras](resultados/run_20261207T2000Z/fig_tp.png)

![Confiança do YOLO minuto a minuto](resultados/run_20261207T2000Z/fig_confianca_tempo.png)

**Falsos positivos:** névoa sobre a serra (a bm-e marca o mesmo ponto em 100 % das imagens sem fumaça), bordas de nuvem (hp-s) e nuvens finas no céu (vo-n). A confiança desses erros (até 0,70) é igual à das detecções corretas.

![Falsos positivos antes do fogo](resultados/run_20261207T2000Z/fig_fp.png)

### Segmentação (SAM 2.1) e série temporal

![Máscaras do SAM nas 6 câmeras](resultados/run_20261207T2000Z/fig_mascaras.png)

| Câmera | Minutos com máscara | Área mediana | IoU com o minuto anterior (mediana) |
|---|---|---|---|
| bm-e | 40 | 1.335 px | 0,79 |
| hp-e | 33 | 855 px | 0,74 |
| mg-e | 36 | 2.684 px | 0,54 |
| hp-s | 17 | 1.696 px | 0,53 |
| vo-n | 13 | 10.860 px | 0,40 |
| vo-w | 11 | 7.930 px | 0,73 |

As máscaras são tratadas como **propostas a revisar**: em fumaça fina e difusa, o SAM tende a recortar só o núcleo mais denso.

![High Point South, 18 min depois da fumaça: caixa do YOLO e máscara do SAM](imagens/plumas/hp-s-mobo-c_mais018min_painel.png)

### Super-resolução (12 recortes de 640 px, reduzidos 4× e ampliados de volta)

| Versão | PSNR | SSIM | Detectou | IoU da máscara com a original |
|---|---|---|---|---|
| Original | — | — | 75 % | 1 |
| Bicúbica (sem SR) | 38,1 dB | 0,916 | 58 % | 0,42 |
| ESPCN | 37,5 dB | 0,907 | 67 % | 0,45 |
| FSRCNN | 37,4 dB | 0,905 | 58 % | 0,43 |

A super-resolução não melhora a fidelidade dos pixels (PSNR e SSIM), mas o ESPCN recupera parte da detecção. Com 12 recortes, a diferença é pequena.

No OpenCV 5.1 do Colab, as funções de super-resolução foram removidas. Por isso o notebook roda o ESPCN e o FSRCNN com um OpenCV 4 instalado à parte, num subprocesso.

### Vento ERA5 × deslocamento aparente

Vento a 100 m de ≈ 4,2 m/s, soprando para ≈ 63° (nordeste). A componente lateral prevista em cada câmera é U_direita = U·sin(θ_vento − β_câmera).

| Câmera | Previsto (lateral) | Medido (Δx) | Intervalos | Sinal compatível? |
|---|---|---|---|---|
| bm-e | −0,56 m/s | −0,04 m/s | 31 | sim, mas ambos ≈ 0 |
| mg-e | −1,77 m/s | −0,04 m/s | 26 | sim, bem mais fraco |
| hp-e | −4,22 m/s | +0,05 m/s | 23 | não |
| hp-s | −4,25 m/s | +1,46 m/s | 3 | não (poucos dados) |
| vo-n | +3,71 m/s | +6,98 m/s | 2 | sim (poucos dados) |
| vo-w | +3,75 m/s | −0,32 m/s | 2 | não (poucos dados) |

O resultado é **inconclusivo**. Nas câmeras com muitos intervalos, o centroide quase não se move de lado: num fogo pequeno, a base da pluma fica presa à fonte. E mesmo onde o sinal bate, isso é compatibilidade, não causalidade.

![Geometria de observação e vento](resultados/run_20261207T2000Z/fig_mapa_vento.png)

### Por que usar várias câmeras

- **Distâncias diferentes** (5 a 23 km): a mesma pluma aparece grande e nítida numa câmera e pequena em outra. Isso testa o detector em escalas diferentes.
- **Fundos diferentes** (céu, serra, névoa, nuvem): o que é falso positivo numa câmera é detecção correta em outra, e o conjunto reduz o erro.
- **Ângulos opostos em relação ao vento:** a vo vê o fogo de um lado e as outras do lado oposto. O mesmo vento deveria empurrar a pluma para lados contrários na imagem, o que dá um teste mais forte do que uma câmera sozinha.
- **Redundância no tempo:** quando uma câmera perde a pluma (contraste, nuvem), outra ainda a vê. A primeira detecção do conjunto saiu em 1 min.

## Limitações

- Não há vídeo próprio: usei dados públicos e documentados.
- O rótulo de teste é por imagem, não por caixa.
- Com 1 imagem por minuto, movimentos rápidos se perdem.
- A conversão de pixels para metros é aproximada: m/px ≈ D·tan(90°/3072), sem calibração.
- O ERA5 é uma grade de ≈ 30 km, de hora em hora, sem o vento do vale nem a convecção do próprio fogo.
- O modelo gaussiano foi feito para chaminé em terreno plano, então aqui a comparação é só qualitativa.
- O treino foi curto (18 min no Colab), com 55 % de falsos positivos, e o limite de tempo deixa o treino não exatamente repetível.

## Estrutura

```
notebook/    notebook do Google Colab (pipeline completo)
resultados/  tabelas CSV, figuras, pesos (best_*.pt) e registro JSON de cada execução
imagens/     painéis (imagem inteira + zoom com a máscara) das plumas e falsos positivos da execução final
```

## Créditos dos dados

- Imagens: HPWREN / UC San Diego, FIgLib (http://hpwren.ucsd.edu/)
- Treino: Pyronear, `pyronear/pyro-sdis` (Apache-2.0)
- Incêndio: CAL FIRE
- Vento: ERA5 (Copernicus / ECMWF), acessado pelo Open-Meteo
- Modelos: Ultralytics YOLO26 e SAM 2.1
