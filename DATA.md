# Data provenance

The graph inputs are published through the Stanford Large Network Dataset Collection. The download helper retrieves the named compressed files from the links on the six dataset pages and checks their bytes against the digests from the original experiments. Dataset-specific provenance, contributor credits and access information are given on the pages linked below. [Stanford SNAP collection and citation](https://snap.stanford.edu/data/)

| Input archive | Experimental role | Source and attribution |
| --- | --- | --- |
| `CollegeMsg.txt.gz` | Naturally changing private-message contact graph, represented by sender ID, recipient ID and timestamp | Panzarasa, Opsahl and Carley (2009). SNAP releases a parsed version of the network provided by Tore Opsahl. [Dataset page](https://snap.stanford.edu/data/CollegeMsg.html) |
| `email-Eu-core-temporal.txt.gz` | Naturally changing graph of anonymized email contacts within one institution | Paranjape, Benson and Leskovec (2017). We use the full temporal core. [Dataset page](https://snap.stanford.edu/data/email-Eu-core-temporal.html) |
| `sx-mathoverflow-a2q.txt.gz` | Naturally changing answer-author to question-author graph | Paranjape, Benson and Leskovec (2017). The network was derived from the Stack Exchange Data Dump. [Dataset page](https://snap.stanford.edu/data/sx-mathoverflow.html) |
| `email-Eu-core.txt.gz` | Static email graph for simulated changes | Yin, Benson, Leskovec and Gleich (2017) and Leskovec, Kleinberg and Faloutsos (2007). [Dataset page](https://snap.stanford.edu/data/email-Eu-core.html) |
| `ca-GrQc.txt.gz` | Static undirected General Relativity and Quantum Cosmology collaboration graph for simulated changes | Leskovec, Kleinberg and Faloutsos (2007), derived from arXiv coauthorship records. [Dataset page](https://snap.stanford.edu/data/ca-GrQc.html) |
| `wiki-Vote.txt.gz` | Static directed Wikipedia voting graph for simulated changes | Leskovec, Huttenlocher and Kleinberg (2010), using Wikipedia administrator elections. [Dataset page](https://snap.stanford.edu/data/wiki-Vote.html) |

The repository distributes experimental measurements and code. Readers obtain the original graph archives directly from SNAP. The SNAP software license describes its graph-analysis library; the linked dataset pages identify the sources of the research inputs. Questions about reuse of the underlying datasets can be directed to the collection maintainers. [SNAP software license](https://snap.stanford.edu/snap/license.html) · [SNAP dataset contacts](https://snap.stanford.edu/contact.html)
