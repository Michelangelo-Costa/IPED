# Documentação técnica do AIGCD

Descrição da arquitetura do módulo, de como ele se integra ao IPED, dos arquivos criados e
alterados e das limitações conhecidas. Para instalar e usar, veja
[INSTALACAO_E_USO.md](INSTALACAO_E_USO.md).

---

## 1. Visão geral

O AIGCD (*AI-Generated Content Detection*) adiciona ao IPED a detecção de imagens geradas por
Inteligência Artificial. Ele funciona em duas fases:

1. **Processamento** (`iped.exe`): a tarefa `AIGCDTask` executa um modelo ConvNeXt V2 em cada
   imagem do caso e grava no índice Lucene o score `aigcd:score:image` (0 a 1) e a
   identificação do detector que o produziu.
2. **Análise** (`IPED-SearchApp`): o painel `AIGCDPanel` exibe o score da imagem selecionada e
   uma análise descritiva (interpretação, limitações daquela imagem e detector usado), e a
   árvore de filtros da aba IA permite listar as imagens por faixa (Alto, Médio, Baixo).

Toda a inferência é local (offline), o que preserva a cadeia de custódia das evidências.

```mermaid
flowchart LR
    subgraph P["Fase 1: processamento (iped.exe)"]
        CFG["IPEDConfig.txt<br/>enableAIGCDDetector"] --> ENG["IPED Engine"]
        TI["TaskInstaller.xml"] --> ENG
        ENG --> TASK["AIGCDTask<br/>lib/iped-aigcd-plugin.jar"]
        TASK --> ORT["ONNX Runtime<br/>lib/onnxruntime.jar"]
        TASK --> MOD["models/convnext-ai-detector/<br/>model.onnx"]
    end
    TASK -- "grava aigcd:score:image" --> IDX[("Índice Lucene<br/>do caso")]
    subgraph A["Fase 2: análise (IPED-SearchApp)"]
        PAN["AIGCDPanel<br/>(aba IA)"]
        FIL["Filtros Alto / Médio / Baixo<br/>(AIFiltersConfig.json)"]
    end
    IDX -- "loadDoc(doc)" --> PAN
    IDX -- "consulta por faixa" --> FIL
```

O diagrama de sequência mostra as chamadas nas duas fases:

![Diagrama de sequência do AIGCD](diagramas/aigcd_sequence.png)

| Diagrama | Imagem | Fonte PlantUML |
|---|---|---|
| Arquitetura | [PNG](diagramas/aigcd_architecture.png) | [puml](diagramas/aigcd_architecture.puml) |
| Classes | [PNG](diagramas/aigcd_class_diagram.png) | [puml](diagramas/aigcd_class_diagram.puml) |
| Casos de uso | [PNG](diagramas/aigcd_use_case.png) | [puml](diagramas/aigcd_use_case.puml) |
| Sequência | [PNG](diagramas/aigcd_sequence.png) | [puml](diagramas/aigcd_sequence.puml) |

Para gerar as imagens de novo, dentro de `diagramas/`:
`java -jar plantuml.jar -charset UTF-8 -tpng -Sdpi=130 *.puml`.

---

## 2. Modelo de detecção

| Item | Valor |
|---|---|
| Arquitetura | ConvNeXt V2 Base (`convnextv2_base` do timm), 2 classes |
| Autor e origem | Toufik Abbadi (xRayon), [huggingface.co/xRayon/convnext-ai-images-detector](https://huggingface.co/xRayon/convnext-ai-images-detector) |
| Licença | MIT ([../modelo/LICENSE](../modelo/LICENSE)) |
| Checkpoint usado | `checkpoint_phase2.pth` |
| Formato no plugin | ONNX, opset 17, cerca de 335 MB |
| Entrada | `pixel_values` [lote, 3, 256, 256] |
| Saída | `logits` [lote, 2]; índice 0 = real, índice 1 = gerada por IA |
| SHA-256 | `d9b32082803010ab2eb701f193fd853373a3d49f8429bff7bb63ec8664f907fb` |
| Caminho esperado | `<raiz do IPED>/models/convnext-ai-detector/model.onnx` |

O ONNX é gerado pelo script [../modelo/export_onnx.py](../modelo/export_onnx.py) e o resultado
é idêntico, byte a byte, ao arquivo publicado (detalhes em
[../modelo/README.md](../modelo/README.md)).

### 2.1 Preparo da imagem

Implementado em Java no `ImagePreprocessor`, equivalente ao `test_transforms` do autor do modelo
(`Resize(288)`, `CenterCrop(256)` e `Normalize` do torchvision):

1. redimensionamento do lado menor para 288 px, com filtro bilinear e suavização (*antialias*);
2. recorte central de 256×256 px;
3. normalização por canal com média (0,485; 0,456; 0,406) e desvio (0,229; 0,224; 0,225) do
   ImageNet.

O filtro segue o algoritmo do Pillow em ponto fixo, e o `ImagePreprocessorTest` confere que o
recorte é igual ao do Pillow, pixel a pixel, para imagens ampliadas, reduzidas, alongadas e em
tons de cinza. Exceção: em JPEG com perfil de cor embutido, o leitor do Java converte as cores
ao abrir o arquivo, e o recorte pode diferir um pouco. No caso de 3.219 imagens, isso mudou o
score em mais de 0,001 em 10 delas e não mudou nenhuma de faixa.

### 2.2 Correção do preparo da imagem

Até novembro de 2026, a redução da imagem usava a interpolação bicúbica do Java2D, que não
suaviza ao reduzir. O detector recebia uma textura diferente da que conhece, e o erro crescia
com o tamanho da imagem. O defeito foi encontrado ao comparar o score de algumas imagens dentro
e fora do IPED, com o mesmo modelo. Resultado no mesmo caso de 3.219 imagens:

| Medida (faixa Alto) | Antes | Depois |
|---|---|---|
| GenImage original: detecção / falsos positivos | 92,9% / 2,6% | 97,3% / 1,9% |
| GenImage em JPEG: detecção / falsos positivos | 43,6% / 2,9% | 53,7% / 2,4% |
| Midjourney (1024 px), original: detecção | 77% | 98% |
| Fotos do ChatGPT e do Gemini detectadas | 2 de 8 | 7 de 8 |
| Fotos reais de celular em Alto (falso positivo) | 2 de 4 | 3 de 4 |

Casos processados antes da correção precisam ser processados de novo para ter o score correto.
Eles são reconhecidos pelo texto "não registrado" no campo Detector da análise descritiva.

### 2.3 Score

Softmax sobre os dois logits; o score é a probabilidade da classe 1:
`score = exp(l1) / (exp(l0) + exp(l1))`.

---

## 3. Integração com o IPED

### 3.1 Pontos de integração

| Ponto do IPED | Como o AIGCD se integra |
|---|---|
| Pipeline de processamento | `AIGCDTask` estende `AbstractTask` e é registrada em `TaskInstaller.xml` |
| Configuração | `EnableTaskProperty("enableAIGCDDetector")` lê a flag do `IPEDConfig.txt` |
| Índice do caso | `item.setExtraAttribute("aigcd:score:image", score)`; o IPED indexa o float como `FloatPoint` (consultas por faixa) e `StoredField` (leitura pelo painel) |
| Árvore de filtros da aba IA | grupo "AIGCD - Image Score" em `AIFiltersConfig.json`, com ícones e rótulos traduzidos |
| Interface | `AIGCDPanel` e a análise descritiva adicionados à aba IA em `App.java`; `FileProcessor.java` repassa o documento selecionado ao painel |
| Metadados | os campos `aigcd:*` são atributos extras do item e aparecem sozinhos em Metadados → Propriedades Avançadas, na busca e na exportação para CSV |

### 3.2 Empacotamento

O módulo `iped-aigcd-plugin` é um módulo Maven próprio e **dependência do `iped-app`**. Na
compilação, o JAR do módulo e o do ONNX Runtime são copiados para `lib/` e listados no
manifesto do `iped.jar` e do `iped-search-app.jar`, como os demais módulos do IPED. Cada caso
processado leva uma cópia da aplicação, então os casos já contêm esses JARs.

> Histórico: as primeiras versões copiavam o JAR para `lib/` (pasta que o inicializador não
> varre, pois só carrega os JARs listados no manifesto) e o ONNX Runtime para `plugins/`
> (reservada pelo IPED a bibliotecas que não podem ser embutidas por licença). Funcionava
> apenas por causa de uma cópia manual na pasta `plugins/` e exigia copiar arquivos para cada
> caso. A versão atual eliminou esses passos manuais.

### 3.3 Filtros por faixa e idioma

As faixas são declaradas com limites contíguos:

```json
{"name": "High",   "value": "[0.70 TO *]"},
{"name": "Medium", "value": "[0.40 TO 0.70}"},
{"name": "Low",    "value": "[* TO 0.40}"}
```

`}` indica limite superior exclusivo, de modo que todo score pertence a exatamente uma faixa.
Duas alterações em `SimpleNodeFilterSearch` (iped-engine) tornam isso possível:

1. valores terminados em `}` passam a ser reconhecidos como faixa (antes eram tratados como
   frase entre aspas);
2. os limites numéricos, escritos na configuração com ponto decimal, são convertidos para o
   formato do idioma da interface antes da consulta. O `QueryBuilder` do IPED interpreta
   números no formato do idioma; sem a conversão, `0.70` virava 70 em pt-BR, de, es e it
   (todas as imagens caíam em Baixo) e 0 em fr. Os filtros inteiros já existentes no IPED não
   são afetados.

### 3.4 Painel

A classe `AIGCDAnalysis` classifica o score com os mesmos limites dos filtros
(`HIGH_THRESHOLD = 0.70f`, `MEDIUM_THRESHOLD = 0.40f`), definidos uma única vez. A porcentagem
exibida é truncada, nunca arredondada, para não cruzar a fronteira de uma faixa: um score de
0,6951 aparece como 69%, Médio, e está no filtro Médio. O `AIGCDPanel` cuida só da apresentação.

### 3.5 Análise descritiva

Abaixo da árvore de filtros, a análise descritiva complementa o score da imagem selecionada com:

- **Resultado** e **interpretação** da faixa, inclusive o que ela não prova;
- **Limitações para aquela imagem**, quando se aplicam;
- **Próximo passo** sugerido ao perito;
- **Detector** usado, versão do ONNX Runtime, área analisada e SHA-256 do modelo.

| Limitação | Quando aparece | Origem |
|---|---|---|
| Muito pequena | lado menor abaixo de 128 px | 128 px é o menor tamanho com bom resultado no teste (BigGAN); em 32 px o acerto foi próximo do acaso |
| Área parcial | menos de 50% da área no recorte central | imagens alongadas perdem as bordas |
| JPEG | arquivo JPEG com score Médio ou Baixo | a recompressão derrubou a detecção no teste |
| Câmera | arquivo com marca ou modelo de câmera e score Médio ou Alto | fotos reais de celular receberam Alto no teste |

O texto sai de regras fixas, então a mesma imagem tem sempre a mesma descrição. Ele descreve o
resultado e os limites do detector; não explica por que o modelo deu aquele score.

---

## 4. Arquivos criados e alterados

Em relação ao IPED oficial (`sepinf-inc/IPED`):

### Novos

| Arquivo | Descrição |
|---|---|
| `iped-aigcd-plugin/pom.xml` | Módulo Maven (dependência: ONNX Runtime 1.17.0) |
| `iped-aigcd-plugin/src/main/java/iped/aigcd/AIGCDTask.java` | Tarefa de inferência |
| `iped-aigcd-plugin/src/main/java/iped/aigcd/ImagePreprocessor.java` | Preparo da imagem para o modelo |
| `iped-aigcd-plugin/src/test/java/iped/aigcd/ImagePreprocessorTest.java` | Testes do preparo da imagem |
| `iped-app/src/main/java/iped/app/ui/AIGCDPanel.java` | Painel e análise descritiva da aba IA |
| `iped-app/src/main/java/iped/app/ui/AIGCDAnalysis.java` | Leitura do índice, faixas e limitações |
| `iped-app/src/test/java/iped/app/ui/AIGCDAnalysisTest.java` | Testes das faixas, das limitações e dos textos nos 6 idiomas |
| `iped-app/src/main/resources/iped/app/ui/filter/AIGCDImage.*.png` | 4 ícones da árvore de filtros |

### Alterados

| Arquivo | Alteração |
|---|---|
| `pom.xml` | Inclui o módulo `iped-aigcd-plugin` |
| `iped-app/pom.xml` | Dependência do `iped-aigcd-plugin` |
| `iped-app/src/main/java/iped/app/ui/App.java` | Adiciona o `AIGCDPanel` e a análise descritiva à aba IA |
| `iped-app/src/main/java/iped/app/ui/FileProcessor.java` | Chama `aigcdPanel.loadDoc(doc)` ao selecionar um item |
| `iped-engine/src/main/java/iped/engine/search/SimpleNodeFilterSearch.java` | Faixas com limite exclusivo e limites independentes do idioma |
| `iped-app/resources/config/IPEDConfig.txt` | Flag `enableAIGCDDetector` |
| `iped-app/resources/config/conf/TaskInstaller.xml` | Registra `iped.aigcd.AIGCDTask` |
| `iped-app/resources/config/conf/AIFiltersConfig.json` | Grupo de filtros "AIGCD - Image Score" |
| `iped-app/resources/localization/iped-ai-filters*.properties` | Rótulos dos filtros (6 idiomas) |
| `iped-app/resources/localization/iped-desktop-messages*.properties` | Textos do painel (6 idiomas) |

Arquivos exclusivos do fork, fora do código do IPED: a pasta `aigcd/` e os ajustes de
`.gitignore` e `README.md`.

---

## 5. Configuração

| Parâmetro | Onde | Padrão |
|---|---|---|
| `enableAIGCDDetector` | `IPEDConfig.txt` | `true` neste fork |
| Caminho do modelo | fixo no código: `models/convnext-ai-detector/model.onnx` | — |

Se o modelo não existir, a tarefa registra um aviso no log e o processamento continua
normalmente, sem score.

---

## 6. Campos e faixas

| Campo | Modalidade | Situação |
|---|---|---|
| `aigcd:score:image` | Imagem | Score, de 0 a 1 |
| `aigcd:detector:image` | Imagem | Nome do modelo, informado só se o SHA-256 for o do modelo conhecido |
| `aigcd:modelSha256:image` | Imagem | SHA-256 do arquivo do modelo usado |
| `aigcd:runtime:image` | Imagem | Versão do ONNX Runtime |
| `aigcd:analyzedArea:image` | Imagem | Fração da área vista pelo detector (0 a 1) |
| `aigcd:scale:image` | Imagem | Ampliação (acima de 1) ou redução (abaixo de 1) antes da análise |
| `aigcd:score:video`, `:audio`, `:text` | Vídeo, áudio, texto | Previstos para versões futuras |

| Faixa | Regra |
|---|---|
| Alto | score ≥ 0,70 |
| Médio | 0,40 ≤ score < 0,70 |
| Baixo | score < 0,40 |

---

## 7. Padrões de código seguidos

| Padrão do IPED | Aplicação no AIGCD |
|---|---|
| Inicialização única entre threads | `AtomicBoolean` + `synchronized` em `init()` e `finish()`, como no `ImageSimilarityTask` |
| Habilitação de tarefas | `EnableTaskProperty` com a flag `enableAIGCDDetector` |
| Itens fora do caso | `process()` verifica `isToAddToCase()` antes de processar |
| Robustez | falha em uma imagem gera aviso no log e não interrompe o caso |
| Internacionalização | todos os textos via `Messages.getString()`, em 6 idiomas |
| Licença | cabeçalho GPL nos arquivos novos |

---

## 8. Requisitos verificados

Resultados de um caso com 3.219 imagens ([../avaliacao/](../avaliacao/)):

| Requisito | Evidência | Situação |
|---|---|---|
| Score gravado para todas as imagens | 3.219 de 3.219 imagens com score | Atendido |
| Painel e filtros na aba IA | Observados na interface, em inglês e português | Atendido |
| Faixas sem lacuna | Alto 1.188 + Médio 52 + Baixo 1.979 = 3.219 | Atendido |
| Operação offline | Inferência local, sem chamadas de rede | Atendido |
| Desempenho (até 300 ms por imagem) | cerca de 99 ms por imagem | Atendido |
| Robustez | nenhuma falha em JPEG/PNG, RGB/RGBA, de 32×32 a 3456×4608 px | Atendido |
| Reprodutibilidade do modelo | ONNX regenerável byte a byte e SHA-256 gravado junto a cada score | Atendido |
| Preparo da imagem igual ao do autor do modelo | recortes idênticos aos do Pillow nos testes automáticos | Atendido |

---

## 9. Limitações conhecidas

- **Interface:** o IPED não oferece ponto de extensão para que um plugin adicione painéis à
  interface; por isso `App.java` e `FileProcessor.java` precisam ser alterados.
- **Caminho do modelo** fixo no código; trocar de modelo exige substituir o arquivo.
- **Formatos:** a leitura usa `ImageIO`, que não lê WEBP nem HEIC sem bibliotecas adicionais.
- **Modelo:** queda de detecção após recompressão JPEG, desempenho próximo do acaso em imagens
  de 32×32 px e scores altos em fotos reais de celular (3 de 4, em uma amostra pequena; ver
  [../avaliacao/](../avaliacao/)).
- **Recorte central:** as bordas da imagem não são analisadas. Uma foto 4:3 tem 59% da área
  vista pelo detector.
- **Calibração:** o modelo concentra os scores nos extremos e erra com confiança alta; a faixa
  Médio é pouco usada.

## 10. Trabalhos futuros

1. Arquivo de configuração próprio para o caminho do modelo e os limites das faixas.
2. Mapa de calor com as regiões que mais pesaram no score, como segunda saída do modelo ONNX.
3. Avaliar ou ajustar modelos mais robustos a recompressão e a fotos de celular.
4. Detecção em vídeo, áudio e texto.
5. Propor ao IPED um mecanismo de extensão da interface por plugins.
6. Contribuição ao repositório oficial (`sepinf-inc/IPED`) por pull request, contendo apenas o
   código (sem a pasta `aigcd/`) e com `enableAIGCDDetector = false` por padrão, já que o
   modelo não é distribuído com o IPED.
