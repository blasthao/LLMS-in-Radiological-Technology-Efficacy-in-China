# LLMs in Radiological Technology Education: Statistical Analysis and Reproducibility

# 大语言模型在放射医学技术教育中的统计分析与结果复现

This repository provides the processed analysis datasets and Python scripts used to support the statistical analyses and figures in our study evaluating six large language models (LLMs) in Chinese radiological technology education.

本仓库公开本研究使用的整理后分析数据及Python代码，用于支持六种大语言模型在中国放射医学技术教育研究中的统计分析与图表复现。

**Copyright Notice / 版权声明**

Only non-identifiable analytical data are shared. Original examination questions, answer options, correct answers, and published reference explanations are not publicly distributed because of copyright restrictions.

本仓库仅公开非识别性统计分析数据。由于版权限制，不公开原始考试题目、备选项、标准答案及出版物参考解析。

## 1. Repository Structure / 文件结构

```text
.
├── README.md
├── analyze_table2.py
├── analyze_table3.py
├── analyze_table4.py
├── data_table2.xlsx
├── data_table3.xlsx
└── data_table4.xlsx
```

## 2. Dataset Description / 数据说明

| Dataset | Description / 内容 |
|---|---|
| `data_table2.xlsx` | Objective answer accuracy data for six LLMs / 六种模型的客观答题准确率数据 |
| `data_table3.xlsx` | Subjective explanation quality ratings from two raters / 两名评价者的解释质量评分数据 |
| `data_table4.xlsx` | Baseline-selected high-error questions and 2025–2026 model-panel comparison / 基线高错误率题目及2025–2026年模型组比较数据 |

### Examination levels / 考试层级

- Junior Technician Level（初级〔士〕）
- Junior Technologist Level（初级〔师〕）
- Intermediate Technologist Level（中级〔主管技师〕）

### Examination subjects / 考试科目

- Basic Knowledge（基础知识）
- Relevant Professional Knowledge（相关专业知识）
- Professional Knowledge（专业知识）
- Professional Practice Ability（专业实践能力）

*Professional Practice Ability refers to a text-based examination subject and does not represent actual hands-on clinical skills.*

*Professional Practice Ability指文本型专业知识考核科目，不代表实际临床操作技能。*

### Evaluated models / 评价模型

Kimi, DeepSeek, Qwen3-Max, Doubao, Gemini 2.5 Pro, and ChatGPT.

六种模型：Kimi、DeepSeek、Qwen3-Max、Doubao、Gemini 2.5 Pro和ChatGPT。

*Model column names in the Excel files follow the original data and script definitions. They should not be interpreted as substitutes for the exact API model identifiers documented in the study.*

*Excel中的模型列名遵循原始数据及脚本定义，不应替代论文中根据实际调用记录确认的API模型版本名称。*

## 3. Statistical Analyses / 统计分析

**Table 2 – Objective answer accuracy**

- Accuracy and 95% Wilson confidence intervals.
- Cochran's Q tests with Holm correction.
- Pairwise exact McNemar tests.
- Binomial mixed-effects logistic regression.
- Sensitivity analysis restricted to Type A questions.

**表2——客观答题准确率**

- 准确率及95% Wilson置信区间；
- Cochran's Q检验及Holm校正；
- 两两精确McNemar检验；
- 二项分布混合效应逻辑回归；
- 仅纳入A型题的敏感性分析。

**Tables 3–4 – Explanation quality and inter-rater agreement**

- Friedman tests with Holm correction.
- Pairwise Wilcoxon signed-rank tests.
- Score distributions and Kendall's W.
- Intraclass correlation coefficient and weighted Cohen's kappa.
- Question-level bootstrap confidence intervals.

**表3–4——解释质量及评价者间一致性**

- Friedman检验及Holm校正；
- 两两Wilcoxon符号秩检验；
- 评分分布及Kendall's W；
- 组内相关系数及加权Cohen's kappa；
- 题目层面Bootstrap置信区间。

**Table 5 and Figure 3 – Exploratory analysis of baseline-selected high-error questions**

A total of 147 questions were selected from the 2025 baseline assessment: 74 questions answered incorrectly by all six models and 73 questions answered correctly by only one model. Questions were classified into five knowledge categories. Accuracy differences between the 2025 baseline model panel and the 2026 follow-up model panel were evaluated descriptively using question-level bootstrap resampling.

**表5和图3——基线高错误率题目的探索性分析**

从2025年基线测试中筛选147道题目，包括六种模型全部答错的74道题，以及仅一种模型答对的73道题。题目进一步归入五个知识类别，并通过题目层面Bootstrap重抽样，对2025年基线模型组与2026年后续模型组的准确率差异进行描述性分析。

The 2025 and 2026 assessments used different model versions. Therefore, this comparison is exploratory and descriptive and should not be interpreted as longitudinal performance improvement within individual models.

由于2025年和2026年使用的模型版本并不完全相同，该比较仅用于探索性、描述性分析，不能解释为单个模型自身的纵向性能提升。

## 4. Software and Dependencies / 软件环境与依赖

Python 3.10 or later is recommended.

建议使用Python 3.10或更高版本。

Install the main dependencies:

```bash
python -m pip install numpy pandas scipy matplotlib statsmodels openpyxl
```

The Table 3 and Table 5 analysis workflows also use the `artifact_tool` package for spreadsheet input/output. Please ensure that a compatible version is available in your Python environment before running these scripts.

表3和表5相关分析流程还使用`artifact_tool`进行Excel文件读写。运行相应脚本前，请确认本地Python环境已配置兼容版本。

## 5. Running the Scripts / 运行代码

Place the corresponding Excel files in the same directory as the Python scripts.

请将相应Excel数据文件与Python脚本放在同一目录下。

**Table 2 / 表2**

```bash
python analyze_table2.py --input data_table2.xlsx --output_dir table2_outputs
```

**Tables 3–4 / 表3–4**

```bash
python analyze_table3.py --input data_table3.xlsx --output_dir table3_outputs --bootstrap 1000
```

**Table 5 and Figure 3 / 表5和图3**

```bash
python analyze_table4.py --input data_table4.xlsx --output_dir table4_outputs --bootstrap 10000
```

The scripts generate statistical result files, data quality reports, and figures in the specified output directories.

脚本将在指定输出目录中生成统计结果文件、数据质量检查报告及相关图表。

## 6. Reproducibility and Data Use / 结果复现与数据使用

1. The public datasets contain analytical variables only and do not include copyrighted examination materials.

   公开数据仅包含统计分析变量，不包含受版权保护的原始考试材料。

2. Model names and API identifiers should be verified against the original model-calling records.

   模型名称及API版本应以原始模型调用记录为准。

3. Changes to the datasets, classification rules, or statistical methods may affect the results and should be documented.

   数据、分类规则或统计方法的任何修改均可能影响分析结果，应予以记录。

4. The 2025–2026 comparison is exploratory and should not be used to infer longitudinal improvement in individual models.

   2025–2026年比较属于探索性分析，不应据此推断单个模型的纵向性能提升。

5. The scripts are provided for research reproducibility and do not constitute independent validation of clinical applicability or professional competency.

   本仓库代码仅用于研究结果复现，不构成对模型临床适用性或专业胜任力的独立认证。

For research use, please cite the associated manuscript and provide the repository URL and the version or commit used.

如在研究中使用本仓库，请引用相关论文，并注明仓库地址及所使用的版本或Commit记录。

---

**Repository purpose / 仓库用途**

This repository supports transparent statistical analysis and reproducibility of the published research. It is not intended for reconstructing or redistributing copyrighted examination materials.

本仓库旨在支持已发表研究的统计分析透明性与结果复现，不用于重建或传播受版权保护的考试材料。
