
# Monitor de Risco e Desempenho Acadêmico

Aplicação web interativa desenvolvida em Python e Streamlit para apoiar o acompanhamento acadêmico e a identificação de risco de evasão/reprovação com base em regras institucionais do curso e em um modelo de **Árvore de Decisão** (`DecisionTreeClassifier`).

## Acesso à Aplicação

Link: https://risco-evasao-escolar-etbpabojh8uhkm8ybnt426.streamlit.app/

## Funcionalidades
- Simulação de perfil discente com **número de faltas** (0 a 20, em um semestre de 80 aulas), **atividades entregues** (0 a 4) e **média de notas** (0 a 10 / 0 a 100).
- Verificação das regras do curso:
  - **20 ou mais faltas** (em 80 aulas): reprovação por falta.
  - **Menos de 1 atividade entregue** (0 de 4): reprovação por falta de atividades.
  - **Média abaixo de 7,0 (70 de 100)**: encaminhamento para prova final.
- Classificação preditiva via Árvore de Decisão e exibição do caminho de decisão percorrido para o caso consultado.

## Estrutura do Repositório
- `streamlit_app.py`: script unificado com geração de dados sintéticos, treinamento do modelo de Árvore de Decisão e interface web em Streamlit.
- `requirements.txt`: dependências Python necessárias para execução local e no Streamlit Cloud.
- `README.md`: documentação do projeto e declaração de uso de IA.

## Como Rodar Localmente
1. Clone o repositório:
   ```bash
   git clone https://github.com/rsrjuniorr/risco-evasao-escolar.git
   cd risco-evasao-escolar
   ```

## Declaração de Uso de Inteligência Artificial

Foram utilizadas ferramentas de Inteligência Artificial como apoio durante o desenvolvimento deste projeto, auxiliando na elaboração, revisão e organização do código, bem como na identificação e correção de possíveis erros.

A implementação, os testes e a validação das funcionalidades foram realizados no contexto do desenvolvimento do projeto, com revisão do conteúdo gerado pelas ferramentas utilizadas.
