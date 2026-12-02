$ErrorActionPreference = "Stop"

$docxPath = (Resolve-Path "report_output/Project_Report.docx").Path
$pdfPath = [System.IO.Path]::Combine((Resolve-Path "report_output").Path, "Project_Report.pdf")

Write-Host "Converting DOCX to PDF using Word COM automation..."
Write-Host "Source DOCX: $docxPath"
Write-Host "Target PDF:  $pdfPath"

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0

try {
    $doc = $word.Documents.Open($docxPath)
    $wdStatisticPages = 2
    $pageCount = $doc.ComputeStatistics($wdStatisticPages)
    Write-Host "Document opened. Page count: $pageCount"
    
    # Update all fields in document
    Write-Host "Updating document fields..."
    $doc.Fields.Update() | Out-Null
    
    foreach ($toc in $doc.TablesOfContents) {
        $toc.Update()
    }
    
    $pages = $doc.ComputeStatistics($wdStatisticPages)
    Write-Host "Computed total pages in Word: $pages"
    
    $doc.Save()
    Write-Host "Saved updated DOCX."
    
    # Export to PDF (17 = wdFormatPDF)
    $wdFormatPDF = 17
    $doc.SaveAs([ref]$pdfPath, [ref]$wdFormatPDF)
    Write-Host "Exported PDF successfully to $pdfPath"
}
finally {
    if ($doc) {
        $doc.Close([ref]$false)
    }
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
    [System.GC]::Collect()
    [System.GC]::WaitForPendingFinalizers()
}

Write-Host "PDF conversion complete."
