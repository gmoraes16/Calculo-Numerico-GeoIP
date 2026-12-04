# Onde está esse IP? — Geolocalização por Latência de Rede

## Apresentação

**Nome do projeto:** Onde está esse IP? — Geolocalização de máquinas por latência de rede como problema de mínimos quadrados não linear.

**Integrantes:** Gabriel Santana Albuquerque de Moraes (177927); Luís Fernando Giaquinto Zólio (185241); Lucas dos Santos Silva (176570); Luís Gustavo Cardoso (185627).

**Objetivo:** Estimar a posição geográfica (latitude e longitude) de uma máquina e o atraso fixo de processamento de rede (viés temporal `b`) utilizando apenas medições de tempo de ida e volta (RTT / ping) até servidores de localização conhecida. O problema é modelado como um sistema de mínimos quadrados não linear sobre a esfera terrestre e resolvido iterativamente pelo método de Gauss-Newton, investigando como a geometria dos servidores (condicionamento numérico e DOP) e as características físicas da rede (rotas não retas e inflação de latência) afetam a precisão da localização.

**Funcionalidades:**
- Cálculo de distâncias ortodrômicas na esfera terrestre pela fórmula de Haversine (formulação estável com `atan2`), conversão para vetores unitários 3D e cálculo de azimute.
- Modelagem de resíduos em quilômetros e cálculo da matriz Jacobiana analítica validada por diferenças finitas centrais.
- Resolução dos subproblemas lineares de mínimos quadrados por duas implementações próprias: Equações Normais via fatoração de Cholesky e fatoração QR via reflexões de Householder, com suporte a precisão simples (`float32`) e dupla (`float64`).
- Método iterativo de Gauss-Newton com amortecimento angular de passo, critérios de parada por norma do passo, variação relativa do resíduo, divergência e limite de iterações, além de registro completo do histórico.
- Cálculo de métricas de diluição de precisão (GDOP, PDOP e TDOP) e número de condição espectral `cond2(G)` no plano tangente local.
- Gerador de redes sintéticas (geometria boa e ruim) e simulador de latências com ruído gaussiano e log-normal reprodutível por semente.
- Coletor automatizado de pings reais (`scripts/coletor_pings.py`) que consolidou 5.371 medições em 414 rodadas ao longo de 14 dias para 13 servidores verificados.
- Cinco scripts de experimentos numéricos reproduzíveis que salvam tabelas em CSV e gráficos na pasta `results/`.

## Como executar

**Ambiente e dependências:** O projeto foi desenvolvido e testado em Python 3.13 (compatível com Python 3.10 ou superior), utilizando as bibliotecas `numpy`, `matplotlib`, `scipy` (usada no Experimento 5 para cálculo do mínimo de referência) e `pytest` (para a suíte de testes). Caso não estejam instaladas, execute no terminal:

```bash
pip install numpy matplotlib scipy pytest
```

**Passos para iniciar e executar:** Após clonar o repositório e acessar a pasta raiz do projeto (`Calculo-Numerico-GeoIP`), execute os comandos abaixo a partir da raiz do repositório.

Para rodar toda a suíte de testes unitários:

```bash
python -m pytest -v tests/
```

Para reproduzir cada um dos cinco experimentos numéricos (os resultados em CSV e os gráficos são gravados automaticamente em `results/`):

```bash
python experiments/exp01_convergencia.py
python experiments/exp02_normais_vs_qr.py
python experiments/exp03_geometria_dop.py
python experiments/exp04_montecarlo.py
python experiments/exp05_dados_reais.py
```

Para executar uma rodada avulsa de coleta de pings reais (opcional, já que a base consolidada de 5.371 medições já está salva em `data/historico_pings.csv`):

```bash
python scripts/coletor_pings.py
```

## Organização do código

O projeto está dividido em cinco diretórios principais na raiz do repositório: `src/`, `tests/`, `experiments/`, `data/` e `results/`, além de `scripts/`.

No diretório `src/` estão os módulos numéricos e de modelagem matemática:
- `src/geo.py`: implementa a distância de círculo máximo (`haversine`), conversão de latitude/longitude para vetores unitários cartesianos (`latlon_to_unit_vector`) e cálculo de direção (`azimute_inicial`), adotando o raio médio terrestre `R = 6371.0 km`.
- `src/model.py`: define o vetor de parâmetros `theta = [lat, lon, beta]` (com `beta = v * b` em km), o cálculo do vetor de resíduos (`residuals`), a Jacobiana analítica (`jacobian_analytical`) e a Jacobiana por diferenças finitas centrais (`jacobian_finite_diff`).
- `src/solvers.py`: contém as implementações próprias de álgebra linear numérica — fatoração de Cholesky (`cholesky`), substituições triangulares (`forward_substitution` e `back_substitution`), resolução via Equações Normais (`solve_normal`), fatoração QR via reflexões de Householder (`householder_qr` e `solve_qr`) e cálculo do número de condição (`cond2`).
- `src/gauss_newton.py`: implementa o laço iterativo `gauss_newton` e a estrutura de retorno `GaussNewtonResult`, armazenando solução final, número de iterações, status de convergência, histórico por iteração e número de condição final.
- `src/dop.py`: projeta a Jacobiana no plano tangente local em km (`jacobian_tangent_km`), inverte `G^T G` via Cholesky próprio e calcula GDOP, PDOP, TDOP e `cond2` (`dop_metrics` e `dop_from_geometry`).
- `src/synthetic.py`: gera redes sintéticas de servidores (`generate_synthetic_network`), calcula coordenadas de destino na esfera (`ponto_destino`) e simula RTTs com ruído gaussiano ou log-normal (`simulate_rtt`).

No diretório `tests/` estão os seis arquivos de testes automatizados (`test_geo.py`, `test_jacobiana.py`, `test_solvers.py`, `test_gauss_newton.py`, `test_dop.py` e `test_synthetic.py`), totalizando 45 testes executados com `pytest`.

No diretório `experiments/` estão os scripts de validação numérica e empírica:
- `experiments/exp01_convergencia.py`: avalia o raio de atração e a taxa de convergência de Gauss-Newton para quatro chutes iniciais (Campinas, Brasília, Manaus e Londres).
- `experiments/exp02_normais_vs_qr.py`: compara Equações Normais e QR em `float32` e `float64` para matrizes com número de condição entre `10^0` e `10^10`.
- `experiments/exp03_geometria_dop.py`: contrasta geometria boa (360 graus), unilateral (leque de 50 graus) e quase colinear, relacionando PDOP, `cond2(G)` e erro de posição.
- `experiments/exp04_montecarlo.py`: executa 1.000 simulações de Monte Carlo por configuração (3 geometrias e 5 níveis de ruído) para verificar a relação teórica `Erro_RMS ≈ sigma_km * PDOP`.
- `experiments/exp05_dados_reais.py`: aplica o modelo aos pings reais coletados para localizar a máquina em São Paulo, comparando velocidade nominal (`100 km/ms`) e calibrada (`50 km/ms`) e analisando resíduos por servidor.

Os arquivos `data/servers.csv` e `data/historico_pings.csv` armazenam, respectivamente, os 13 servidores de referência verificados e a base consolidada de medições reais; os logs brutos de terminal foram mantidos fora do controle de versão via `.gitignore`. A pasta `results/` concentra os arquivos CSV e os gráficos produzidos pelos cinco experimentos.

## Testes

A verificação do projeto combina uma suíte automatizada com 45 testes unitários em `tests/` (todos aprovados em `python -m pytest -v tests/`) e cinco experimentos numéricos. Abaixo estão três casos representativos de validação cobrindo funcionamento normal, entrada inválida e situação limite:

- **Caso 1 — Funcionamento normal (convergência sem ruído e validação da Jacobiana):** Entrada de 8 servidores sintéticos em geometria boa ao redor de São Paulo (`-23.5505, -46.6333`), viés `b = 5.0 ms`, ruído `sigma = 0.0 ms` e chute inicial a cerca de 500 km de distância (`-20.0, -44.0, 0.0`), executando `gauss_newton` pelos dois solvers (`qr` e `normal`). Resultado esperado: convergência em poucas iterações recuperando a posição com erro inferior a `1e-5 km` e o viés com erro inferior a `1e-6 ms`, além de concordância entre Jacobiana analítica e diferenças finitas com erro relativo menor que `1e-6`. Resultado observado: ambos os solvers convergiram recuperando a posição e o viés dentro das tolerâncias exigidas, e todos os 45 testes da suíte `pytest` passaram sem falhas.

- **Caso 2 — Entrada inválida (parâmetros incoerentes e matriz singular):** Chamadas a `generate_synthetic_network` com `n_servers = 2` (insuficiente para 3 incógnitas), `radius_km = 0.0` ou `geometry = "triangular"`, chamada a `simulate_rtt` com `noise_type = "uniforme"`, e passagem de uma matriz de linhas colineares/singulares para `dop_metrics`. Resultado esperado: levantamento de exceção `ValueError` para parâmetros inválidos no gerador sintético e retorno de `inf` para GDOP, PDOP e `cond2` em matriz singular, sem travamento por divisão por zero ou falha de Cholesky não tratada. Resultado observado: todas as exceções `ValueError` foram disparadas corretamente nos testes parametrizados de `test_synthetic.py` e a matriz singular retornou `inf` conforme verificado em `test_dop.py`.

- **Caso 3 — Situação limite (chute extremo, mal-condicionamento severo e dados reais com velocidade nominal):** (a) No Experimento 1, chute inicial em Londres (9.497 km do alvo); (b) no Experimento 2, sistemas lineares com número de condição até `10^10` em `float32` e `float64`; (c) no Experimento 5, dados reais de 12 servidores sul-americanos com velocidade nominal `v = 100 km/ms` versus velocidade calibrada `v = 50 km/ms`. Resultado esperado: detecção de divergência no chute extremo; degradação das Equações Normais em `float32` próximo de `1/sqrt(eps_32) ≈ 2.9e3` enquanto o QR preserva precisão; e necessidade de calibração da velocidade efetiva nos dados reais devido ao fator de circuito da fibra. Resultado observado: Londres foi interrompido pelo detector de divergência após 4 iterações; nas Equações Normais em `float32` o erro ultrapassou 1% em `kappa ≈ 10^3.25` e falhou a partir de `10^4`, enquanto QR em `float64` permaneceu estável até `10^10`; nos dados reais, `v = 100 km/ms` não convergiu em 50 iterações, enquanto `v = 50 km/ms` convergiu em 6 iterações com erro de 64,2 km em relação ao Marco Zero de São Paulo.

## Participação dos integrantes

- **Gabriel Santana Albuquerque de Moraes (177927 — `gmoraes16`):** Estruturação inicial do repositório e do documento de desenho de software, implementação dos módulos matemáticos base (`src/geo.py`, `src/model.py`, `src/solvers.py`, `src/gauss_newton.py` e `src/dop.py`) e seus respectivos testes unitários, implementação do coletor de pings (`scripts/coletor_pings.py`), levantamento dos servidores verificados (`data/servers.csv`), execução da coleta contínua de 5.371 pings ao longo de 14 dias (`data/historico_pings.csv`), integração das branches no GitHub e redação deste README.
- **Luís Gustavo Cardoso (185627 — `cardosoxz`):** Implementação inicial do gerador de dados sintéticos (`src/synthetic.py`), da suíte de testes unitários do módulo sintético (`tests/test_synthetic.py`) e do Experimento 1 (`experiments/exp01_convergencia.py`), com geração das primeiras tabelas e gráficos de convergência.
- **Luís Fernando Giaquinto Zólio (185241 — `lzolio`):** Revisão e integração do módulo sintético e do Experimento 1 na branch de experimentos, além da implementação e execução dos Experimentos 2 (`experiments/exp02_normais_vs_qr.py`) e 3 (`experiments/exp03_geometria_dop.py`) com geração dos respectivos arquivos CSV e gráficos.
- **Lucas dos Santos Silva (176570 — `silvalucas-hub`):** Implementação e execução do Experimento 4 (`experiments/exp04_montecarlo.py`, validação estatística com 1.000 realizações por ponto) e do Experimento 5 (`experiments/exp05_dados_reais.py`, localização com os dados reais de ping e calibração de velocidade efetiva), com geração dos arquivos CSV e gráficos correspondentes.

## Uso de IA e outras fontes

**Fontes bibliográficas e técnicas:** O embasamento matemático e numérico do projeto baseou-se nas referências clássicas da disciplina e da literatura de geolocalização por latência: Strang e Borre (modelagem tipo GPS e métricas DOP), Trefethen e Bau (fatoração QR de Householder, condicionamento e estabilidade das Equações Normais), e Gueye et al. (geolocalização baseada em restrições de latência e limitações da velocidade efetiva em redes reais). Também foram consultadas documentações oficiais de Python, NumPy, Matplotlib, SciPy e servidores públicos brasileiros e sul-americanos (USP, Unicamp, UFRJ, UFMG, UFRGS, UnB, UFMS, UBA, NIC.br e NTP.br).

**Uso de ferramentas de IA:** Foram utilizados assistentes de IA (Gemini / Antigravity) como apoio na organização do cronograma e do documento de especificações, na revisão de trechos de código Python, na geração de casos de teste unitários, na formatação de scripts de gráficos e na revisão textual deste README.

**Verificação da correção:** Todo algoritmo numérico gerado ou revisado com auxílio de IA foi verificado de forma independente por meio de testes automatizados e validações matemáticas: a Jacobiana analítica foi confrontada com diferenças finitas centrais (`erro < 1e-6`), a fatoração de Cholesky e o QR de Householder foram validados quanto à ortogonalidade (`||Q^T Q - I|| < 1e-12`), reconstrução (`||Q R - G|| < 1e-12`) e comparação direta com `numpy.linalg.cholesky` e `numpy.linalg.lstsq`, o módulo de DOP foi conferido contra soluções analíticas fechadas de 4 servidores simétricos, e todos os cinco scripts experimentais foram executados do início ao fim para conferência dos CSVs e gráficos gerados.

## Limitações conhecidas

- **Modelo de Terra esférica:** Adotou-se esfera de raio `R = 6371 km` em vez de elipsoide WGS-84. O erro geométrico dessa aproximação (até cerca de 0,3%) é pequeno frente às incertezas de latência de rede, mas impede precisão subquilométrica.
- **Resolução temporal do comando ping no Windows:** As medições de RTT coletadas no Windows possuem granularidade inteira de 1 ms. Para velocidade efetiva de `50 km/ms`, 1 ms corresponde a cerca de 50 km de alcance, impondo um piso de discretização à estimativa com dados reais.
- **Roteamento físico e inflação de latência:** O modelo pressupõe propagação em linha geodésica a velocidade constante. Na prática, rotas de fibra óptica seguem traçados terrestres/submarinos mais longos que o círculo máximo e podem apresentar assimetria entre ida e volta; por isso, servidores intercontinentais (como Pittsburgh/EUA) precisaram ser filtrados no Experimento 5 e foi necessário calibrar a velocidade efetiva para `50 km/ms`.
- **Não diferenciabilidade e convergência local de Gauss-Newton:** A distância geodésica não é diferenciável quando a estimativa coincide exatamente com a posição de um servidor, e o método de Gauss-Newton puro depende de um chute inicial dentro da bacia de atração (como observado na divergência a partir de Londres e no cenário real com `v = 100 km/ms`). Extensões como Levenberg-Marquardt não foram implementadas por estarem fora do escopo mínimo definido.
- **Entregáveis documentais pendentes:** O código, os testes e os resultados dos cinco experimentos estão concluídos no repositório; o relatório final e os slides de apresentação ainda serão elaborados pelo grupo com base nesses resultados.
