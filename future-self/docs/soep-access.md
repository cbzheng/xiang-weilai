# Getting the German SOEP data

**What you do**

1. Read the part about AI on [DIW Berlin's access page](https://www.diw.de/en/diw_01.c.601584.en/data_access.html). A search summary of it says SOEP data may not be used "in AI applications". I could not open the page from here, so I don't know whether that means chatbots only or also a model we fit ourselves. This could stop the SOEP part.
2. Send the three questions at the end to SOEP and wait for written answers.
3. Send the message below to your institute's data contact, and get the contract signed.

## What I found (December 2026)

*Confirmed* means the linked page says so, as quoted by a search engine unless marked "read". *Older copy* is an undated sample contract on a [document site](https://expydoc.com/doc/9181232/muster--bitte-nicht-ausf%C3%BCllen-). The current contract is what counts.

| Question | Answer | Status |
|---|---|---|
| Who gets the data? | Researchers at research institutions, only for research, through a contract with DIW Berlin. | Confirmed: [SOEP](https://github.com/paneldata/soep-core/blob/master/metadata/study.md) (read) |
| Who signs? | For students, PhD students included, the supervising professor. If the professor already has a contract, an addendum adds you. | Confirmed: [SOEP portal](https://data.soep.de/soep-core) |
| For what? | One named project. No commercial use. | Older copy |
| Cost? | None. | Older copy, [Wikipedia](https://de.wikipedia.org/wiki/Sozio-oekonomisches_Panel) |
| How long? | No official figure. An older [European listing](https://www.jpi-dataproject.eu/Home/Database/149?topicId=10) says about 14 days. Your institution's signature comes on top. | Unconfirmed |
| Storage? | Only people named in the contract may use the data. Delete everything, backups too, when the project ends or you leave. | Older copy |
| Laptop, cloud, a server in another country? | Nothing found. Assume no. | Unconfirmed |
| Outside the EU? | Yes. The EU and countries whose data protection it accepts (Switzerland, Japan, Canada, Israel, a few others) get the full **EU Edition**. All others get the **International Edition**: 95% of households, and East or West instead of the federal state. | Confirmed: [SOEP Companion](http://companion.soep.de/Data%20Structure%20of%20SOEPcore/Editions.html) |
| Sending rows to outside services? | No. Data may not be passed on, not even in changed form. A 2026 team that fitted a language model to SOEP kept everything on university computers. | Older copy; [their paper](https://arxiv.org/abs/2606.11220) (read) |

**Ask for:** SOEP-Core, release **v42** (1984 to 2025), **Stata** files, in the edition your country allows. Not the Teaching Edition, which has half the cases.

## Message to your institute's data contact

> **Subject: Who can sign for the German SOEP data?**
>
> Hello,
>
> For the research project Future U I would like to use the German Socio-Economic Panel (SOEP-Core, release v42). We test whether a statistical model can forecast a person's next five years better than the person does. The data are free, but DIW Berlin needs a data distribution contract, which students cannot sign.
>
> 1. Do we already have a SOEP contract, so that I can be added to it?
> 2. If not, who can sign one?
> 3. Which computer here may hold the data? One is enough, with about 16 GB of memory and 50 GB of free disk. No person's data would leave it.
> 4. Is an ethics or data protection review needed first?
>
> Thank you,
> [your name]

## Questions for SOEP (soepmail@diw.de)

1. May we fit our own prediction models, and run a language model, on SOEP-Core if everything stays on our own computer?
2. May we publish the fitted model and group averages, if no person's record can be read from them?
3. May study participants use the fitted model on a web page?

## The day the data arrive

Unzip them on that computer. In the `future-self` folder run `python -m lives.soep /path/to/soepdata`. It checks the files and prints how many interviews and five-year forecasts each year has, next to the published numbers.
