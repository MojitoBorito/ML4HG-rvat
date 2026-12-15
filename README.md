# Summary-Statistic Frameworks for Enhanced Rare Variant Association

## Project Steps
1. Get acquainted with the provided data and recommended reading 
2. Verify summary statistic equivalence using the gene-level p-values reported in Genebass 
    - MAF / MAC threshold: MAC < 20, MAC = 1
    - Flex RV functions MAF
3. Apply predefined transformations from FlexRV (and beyond), aggregate the pvalues from the tests using ACAT and analyze the resulting associations gain
4. Construct the multi-degree-of-freedom model representing the burden score as a linear combination of transformations; implement corresponding hypothesis testing
    - As an extension: try SBAT approach
5. Perform a comprehensive comparison of different approaches and verify the associations through literature search
6. Perform an analysis and interpretation of the resulting associations (e.g. clustering to fin specific gene-trait modules)
