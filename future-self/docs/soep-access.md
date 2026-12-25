# Getting the German SOEP data

**The short answer on AI.** Language models may not touch the data, even on your own computer. DIW's [AI policy][P] (read on 25 December 2026) exempts other machine-learning methods, but DIW's [access page][A] (read on 25 December 2026) bans "training AI models". So fitting our own forecasting model **needs a written yes first**.

**What you do**

1. Send the message below to your institute's data contact.
2. Send the questions at the end to SOEP and wait for written answers.
3. Have a supervising professor apply for the contract.
4. Keep Claude and every other AI tool away from the data. You run the code on the data yourself. Give an AI only totals, errors and model numbers, never rows, and check error messages before pasting them.

## What DIW's pages say

All links below are on www.diw.de and opened. No form was submitted.

| Question | Answer | Where |
|---|---|---|
| Who may use it? | People at research institutions, for research. Not private individuals. Anyone outside a German university or a recognised German research institute must show that their institution does independent research. | [access page][A], read on 25 December 2026 |
| Students | "Students (including doctoral students) should ask a supervising professor with the same institutional affiliation to submit the application for a data distribution contract." | [access page][A], read on 25 December 2026 |
| Who signs? | The professor applies; the contract is signed for the research institution and by SOEP. Everyone using the data is named and signs a data protection pledge. Joining later: an addendum, co-signed by the person who signed. Each institution where the data are used needs its own contract. | [access page][A], [contract][C], read on 25 December 2026 |
| Email | Official institutional addresses only; "Others won't be accepted!" | [application form][F], read on 25 December 2026 |
| Cost | "DIW Berlin agrees provide the data at no charge." Commercial use: very limited, for a fee. | [contract][C], [access page][A], read on 25 December 2026 |
| How long to get it? | The pages give no figure. The download link lasts 5 days. Passwords come by text message, so you need a mobile number. | [access page][A], [order form][O], read on 25 December 2026 |
| One project or several? | "The data distribution contract is linked to a specific research project." Another project needs an addendum. | [access page][A], read on 25 December 2026 |
| Who may see it? | "not to give or make the data available to any person or institution other than those persons listed […] The same applies to any modified data." | [contract][C], read on 25 December 2026 |
| Storage | Passwords, no access for others, locked storage of copies. You are responsible for technical and organisational protection. | [contract][C], [information sheet, 2020][M], read on 25 December 2026 |
| Private laptop | "which makes it difficult to use private laptops, for example" | [access page][A], read on 25 December 2026 |
| Cloud and remote access | "Keine Datenfernverarbeitungen über das Internet." (No remote data processing over the internet.) The word "cloud" was not found in the pages and PDFs read. SOEP's own remote systems are for sensitive regional data. | [information sheet][M], [regional data][R], read on 25 December 2026 |
| Outside the EU | "Within the EU or the countries of the EEA (and Switzerland)" you get 100%; elsewhere the international 95% set, under a contract with EU standard clauses. The German page adds the Faroe Islands. | [access page][A], [German][Ade], [international contract][Ci], read on 25 December 2026 |
| Deleting | Delete the data, "including all backup copies, auxiliary files, and dump files", when the contract ends or you leave the institution, and tell DIW when and how. | [access page][A], [contract][C], read on 25 December 2026 |
| Publishing | No single records, nothing that identifies a person. Send DIW your publications and cite SOEP with its DOI. Linking with other person data needs written approval. Nothing is said about publishing a fitted model. | [contract][C], read on 25 December 2026 |
| Group averages with an AI | Allowed: "aggregated group or population estimates", and model coefficients or summary statistics. | [AI policy][P], read on 25 December 2026 |

**Ask for:** SOEP-Core **v42** (1984 to 2025, published 1 October 2026), **Stata** files. Also offered: R and CSV. You get the EU Edition (doi 10.5684/soep.core.v42eu) or the International Edition (v42i), depending on your contract. Not the Teaching Edition (50% of cases). There are also remote, on-site and regional add-on editions, which we don't need. Sources: [release][V], [editions][E], [order form][O], read on 25 December 2026.

An earlier version of this note said that other countries with accepted data protection (Japan, Canada, Israel) also get the EU Edition, citing SOEPcompanion. DIW's access page does not say so. Ask if it applies to you.

## Message to your institute's data contact

> **Subject: Who can sign for the German SOEP data?**
>
> Hello,
>
> For the research project Future U I would like to use the German Socio-Economic Panel (SOEP-Core, release v42). We test whether a statistical model can forecast a person's next five years better than the person does. The data are free, but DIW Berlin needs a data distribution contract. Students cannot apply; a supervising professor at the same institution does.
>
> 1. Do we already have a SOEP contract, so that I can be added to it?
> 2. If not, which professor can apply, and who signs for the institution?
> 3. Which institute computer may hold the data? A private laptop is difficult under DIW's rules. About 16 GB of memory and 50 GB of free disk would do.
> 4. Is an ethics or data protection review needed first?
>
> Thank you,
> [your name]

## Questions for SOEP (soepmail@diw.de)

1. Your access page says SOEP data may not be used "in AI applications or for training AI models". Your AI policy says its limit "does not apply to other machine-learning methods, including generative machine-learning methods". May we train our own forecasting models (gradient-boosted trees, neural networks, not language models) on SOEP-Core on our institution's computer?
2. May we publish such a fitted model, if no person's record can be read from it?
3. May study participants use it on a web page, with a language model wording its forecasts from their own answers and never seeing SOEP records?
4. May the computer be an institute server that we reach over the institute's network?

## The day the data arrive

Unzip them on the approved computer, outside any folder an AI tool can read. In the `future-self` folder run `python -m lives.soep /path/to/soepdata` yourself. It checks the files and prints how many interviews and five-year forecasts each year has, next to the published numbers.

## Exact wording on AI

Read on 25 December 2026.

**Access page**, [English][A] and [German][Ade]:

- "Important: In accordance with our SOEP AI and LLM Use Policy, the use of SOEP data in AI applications or for training AI models is not permitted. We reserve the right to take legal action in the event of violations."
- "Wichtig: Die Nutzung von SOEP-Daten in KI-Anwendungen oder zum Training von KI-Modellen ist gemäß unserer SOEP-Richtlinie zur Nutzung von KI und großen Sprachmodellen (LLMs) nicht gestattet. Bei Verstößen behalten wir uns rechtliche Schritte vor."

**AI policy**, [English][P] and [German][Pde]. Each English line is followed by DIW's German.

- "General Statement: Currently, large language models (LLMs) and other AI tools may not be used to manage, process, or analyze SOEP data."
  - "Grundsätzlich gilt: Derzeit dürfen Large Language Models (LLMs) und andere KI-Tools nicht verwendet werden, um SOEP-Daten zu verwalten, zu verarbeiten oder zu analysieren."
- "Under SOEP Data Use Agreements, researchers are forbidden to distribute data or other materials we supply (apart from codebooks and metadata, described below) to other members, organizations, or individuals. This means that the use of LLMs is a violation under our present SOEP Data Use Agreements."
  - "Gemäß den SOEP-Datennutzungsvereinbarungen ist es Forschenden untersagt, die von uns bereitgestellten Daten oder sonstigen Materialien (mit Ausnahme der unten beschriebenen Codebücher und Metadaten) an andere SOEP-Nutzende, Organisationen oder Privatpersonen weiterzugeben. Daher stellt die Nutzung von LLMs nach den derzeitigen SOEP-Datennutzungsbedingungen einen Verstoß gegen die Nutzungsvereinbarung dar."
- Three types, all marked "None" (not permitted): those that keep your data, "e.g., GPT, Llama"; licensed ones that don't; and isolated ones "operated on individual machines or within secure networks". On the last: "we currently do not accept requests to use Type 3 LLMs with SOEP microdata."
  - "Aufgrund dieser ungeklärten Sicherheitsrisiken werden derzeit keine Anträge auf die Nutzung von Typ-3-LLMs mit SOEP-Mikrodaten akzeptiert."
- "It is permissible to use LLMs with our public-facing documentation, codebooks, study-level metadata, and aggregated group or population estimates. However, person-level or household-level microdata must not be provided to or processed by LLMs. This restriction does not apply to other machine-learning methods, including generative machine-learning methods, provided that their use complies with applicable data protection and data-use requirements."
  - "Die Nutzung von LLMs mit öffentlich zugänglichen Dokumentationen, Codebüchern, studienbezogenen Metadaten sowie aggregierten Gruppen- oder Populationsschätzungen ist zulässig. Personen- oder haushaltsbezogene Mikrodaten dürfen jedoch weder an LLMs übermittelt noch von diesen verarbeitet werden. Diese Einschränkung gilt nicht für andere Verfahren des maschinellen Lernens, einschließlich generativer Methoden, sofern deren Nutzung mit den geltenden Datenschutz- und Datennutzungsbestimmungen vereinbar ist."
- "Using an LLM to write analysis code is acceptable as long as no SOEP microdata are uploaded to the LLM."
  - "Ja. Die Nutzung eines LLM zur Erstellung von Analysecode ist zulässig, solange keine SOEP-Mikrodaten an das LLM übermittelt oder hochgeladen werden."
- "Uploading analytic output to an LLM is acceptable as long as no SOEP microdata are uploaded the LLM." (model coefficients, summary statistics)
  - "Ja. Die Übermittlung analytischer Ergebnisse an ein LLM ist zulässig, solange keine SOEP-Mikrodaten an das LLM übermittelt oder hochgeladen werden."
- The policy covers every edition and every distribution route, CNEF included.
  - "Ja. Die Richtlinie gilt für SOEP-Daten auf allen Vertriebs- und Bereitstellungsplattformen."
- On AI code editors that index files: "No. Users must disable this feature or store SOEP microdata outside any directory to which such a tool has access."
  - "Nein. Nutzende müssen diese Funktion deaktivieren oder SOEP-Mikrodaten ausschließlich außerhalb von Verzeichnissen speichern, auf die solche Werkzeuge zugreifen können."

[A]: https://www.diw.de/en/diw_01.c.601584.en/data_access.html
[Ade]: https://www.diw.de/de/diw_01.c.601584.de/datenzugang.html
[P]: https://www.diw.de/en/diw_01.c.1019277.en/soep_ai_and_llm_use_policy.html
[Pde]: https://www.diw.de/de/diw_01.c.1019277.de/soep-richtlinie_zur_nutzung_von_ki_und_grossen_sprachmodellen__llms.html
[C]: https://www.diw.de/documents/dokumentenarchiv/17/diw_01.c.43549.de/dwvertrag_template_en.539858.pdf
[Ci]: https://www.diw.de/documents/dokumentenarchiv/17/diw_01.c.43548.de/soep_vertrag_contract_international_2020.pdf
[F]: https://www.diw.de/documents/dokumentenarchiv/17/diw_01.c.88926.de/soep_application_contract.pdf
[M]: https://www.diw.de/documents/dokumentenarchiv/17/diw_01.c.43536.de/soep_datenschutz_merk2020.pdf
[R]: https://www.diw.de/en/diw_01.c.683748.en/regional_data.html
[O]: https://www.diw.de/en/diw_01.c.357906.en/soep_order_form.html
[V]: https://www.diw.de/en/diw_01.c.1018683.en/edition/soep-core_v42eu__data_1984-2025__eu-edition.html
[E]: https://www.diw.de/en/diw_01.c.683942.en/data_editions_soep-core.html
