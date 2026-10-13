# Project Abacus: Governance & Contribution Guidelines

This document outlines the governance, licensing, and data security standards for the Project Abacus - Harvard Extension School Capstone Project. By continuing to contribute to this project and repository and/or by approving this document, all contributors ratify and apply these standards to all prior and future contributions to ensure the project remains legally sound, strictly open-source, and academically compliant.

## 1. Licensing & Ownership
*   **The MIT License:** This project is intended to be open-source. Accordingly, all code, architectures, data pipelines, and documentation contributed to this repository are perpetually and irrevocably licensed under the [MIT License](LICENSE.txt). 
*   **Commercial Use:** Contributors acknowledge that the open-source MIT License allows anyone (including the contributors themselves, independently) to use, modify, distribute, and commercially exploit the Abacus codebase without restriction, royalty, or duty to account to other contributors.
*   **No Exclusive Transfers:** Because this is a collaboratively authored open-source project, no individual contributor may grant an exclusive commercial license or unilaterally transfer the copyright of the collective repository to any third party.

## 2. Coding Standards
To keep the codebase safe to publish and aligned to the academic standards expected for a Harvard Capstone project, contributors follow these standards:
*   **AI Assistance:** The use of LLMs (e.g., ChatGPT, Claude) is anticipated for architecture and coding assistance. However, in accordance with Harvard Extension School guidelines, human contributors must actively architect and review code to ensure human authorship. 
*  **Provenance:** Contributors are expected not to knowingly commit code that is incompatible with the MIT License (e.g., GPL, AGPL, SSPL-licensed code). 


## 3. Proprietary Data Shield & Liability
To the extent that the project utilizes restricted third-party data, adherence to vendor guidelines is mandatory to prevent unauthorized public distribution.
*   **Restriction on Public Release:** While restricted data may reside in the private development environment, under no circumstances shall any contributor publish, distribute, or publicly expose raw proprietary vendor data, or outputs or derived data (such as neural network weights) explicitly trained on such restricted data, to the extent the vendor prohibits such release.
*   **Git History & Clean Export:** The visibility of this specific development repository must remain Private if restricted data is ever committed to it. Any public open-source release of the Abacus codebase must be executed as a separate, sanitized export (e.g., a new repository initialized without the historical .git folder) completely free of any proprietary data in its commit history. 
*   **Data Abstraction Layer:** Any restricted-vendor-specific table headers, proprietary identifiers, and hard-coded vendor preprocessing scripts are prohibited from being published via the codebase or its outputs, and must be protected behind a vendor-agnostic data abstraction layer before any public release.
*   **Individual Liability:** Contributors acknowledge that academic institutions and data vendors may monitor for data breaches. Any contributor who publicly exposes restricted data assumes sole individual liability for any resulting breach of vendor terms. 

## 4. Academic Publication & Portfolios
Contributors are encouraged to draft sanitized academic papers, methodology overviews, or portfolio summaries (e.g., LinkedIn, resumes) regarding their work on Abacus.
*   **Sanitization:** All publications must strictly comply with the Data Shield policies in Section 3. No proprietary data or vendor-specific schemas may be published.
*   **Independent Publication:** Provided the data shields and MIT licensing standards are maintained, contributors may publish academic or career materials independently.
