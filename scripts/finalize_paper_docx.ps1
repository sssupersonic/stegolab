param(
    [string]$InputDocx,
    [string]$OutputPdf
)

$ErrorActionPreference = "Stop"

function Get-NormalizedText($paragraph) {
    return (($paragraph.Range.Text -replace "`r", "" -replace "`a", "").Trim())
}

function Set-ParagraphFormat($paragraph, $align, $spaceBefore, $spaceAfter, $firstIndent, $leftIndent, $lineRule, $lineSpacing) {
    $paragraph.Alignment = $align
    $paragraph.SpaceBefore = [single]$spaceBefore
    $paragraph.SpaceAfter = [single]$spaceAfter
    $paragraph.FirstLineIndent = [single]$firstIndent
    $paragraph.LeftIndent = [single]$leftIndent
    $paragraph.LineSpacingRule = $lineRule
    $paragraph.LineSpacing = [single]$lineSpacing
}

function Set-ParagraphFont($paragraph, $fontFarEast, $fontAscii, $size, $bold) {
    $range = $paragraph.Range
    if ($fontFarEast) {
        try {
            $range.Font.NameFarEast = $fontFarEast
        }
        catch {
        }
    }
    if ($fontAscii) {
        try {
            $range.Font.NameAscii = $fontAscii
            $range.Font.Name = $fontAscii
        }
        catch {
        }
    }
    $range.Font.Size = [single]$size
    if ($null -ne $bold) {
        $range.Font.Bold = $(if ($bold) { 1 } else { 0 })
    }
}

function Set-KeywordRuns($paragraph, $labelFont, $valueFont, $asciiFont) {
    $text = Get-NormalizedText $paragraph
    if (-not $text) {
        return
    }

    $separator = if ($text.StartsWith("关键词")) { "：" } else { ":" }
    $splitIndex = $text.IndexOf($separator)
    if ($splitIndex -lt 0) {
        return
    }
    $splitIndex += 1

    $labelRange = $paragraph.Range.Duplicate
    $labelRange.End = $labelRange.Start + $splitIndex
    try {
        $labelRange.Font.NameFarEast = $labelFont
    }
    catch {
    }
    try {
        $labelRange.Font.NameAscii = $asciiFont
        $labelRange.Font.Name = $asciiFont
    }
    catch {
    }
    $labelRange.Font.Size = 12
    $labelRange.Font.Bold = 0

    $valueRange = $paragraph.Range.Duplicate
    $valueRange.Start = $labelRange.End
    try {
        $valueRange.Font.NameFarEast = $valueFont
    }
    catch {
    }
    try {
        $valueRange.Font.NameAscii = $asciiFont
        $valueRange.Font.Name = $asciiFont
    }
    catch {
    }
    $valueRange.Font.Size = 12
    $valueRange.Font.Bold = 0
}

function Format-TocParagraph($paragraph, $level) {
    $wdAlignParagraphLeft = 0
    $wdLineSpace1pt5 = 1
    switch ($level) {
        1 {
            Set-ParagraphFormat $paragraph $wdAlignParagraphLeft 0 0 0 0 $wdLineSpace1pt5 18
            Set-ParagraphFont $paragraph "黑体" "Times New Roman" 12 $false
        }
        2 {
            Set-ParagraphFormat $paragraph $wdAlignParagraphLeft 0 0 0 24 $wdLineSpace1pt5 18
            Set-ParagraphFont $paragraph "宋体" "Times New Roman" 12 $false
        }
        3 {
            Set-ParagraphFormat $paragraph $wdAlignParagraphLeft 0 0 0 48 $wdLineSpace1pt5 18
            Set-ParagraphFont $paragraph "宋体" "Times New Roman" 12 $false
        }
    }
}

if (-not $InputDocx) {
    $InputDocx = Get-ChildItem (Join-Path $PSScriptRoot "..\docs\paper") -Filter "*论文模板终稿.docx" | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $OutputPdf) {
    $OutputPdf = [System.IO.Path]::ChangeExtension($InputDocx, ".pdf")
}

$InputDocx = [System.IO.Path]::GetFullPath($InputDocx)
$OutputPdf = [System.IO.Path]::GetFullPath($OutputPdf)
$paperDir = Split-Path $InputDocx -Parent
$metadataPath = Join-Path $paperDir "paper_metadata.json"
$defaultMetadataPath = Join-Path $PSScriptRoot "..\docs\paper\paper_metadata.json"
if (-not (Test-Path $metadataPath)) {
    $metadataPath = $defaultMetadataPath
}
$metadata = Get-Content $metadataPath -Encoding UTF8 | ConvertFrom-Json

$workDir = "D:\CodexHome\tmp\paper_finalize"
New-Item -ItemType Directory -Force -Path $workDir | Out-Null
$workDocx = Join-Path $workDir "paper_final_work.docx"
$workPdf = Join-Path $workDir "paper_final_work.pdf"
Copy-Item -LiteralPath $InputDocx -Destination $workDocx -Force

$wdAlignParagraphLeft = 0
$wdAlignParagraphCenter = 1
$wdAlignParagraphJustify = 3
$wdLineSpaceSingle = 0
$wdLineSpace1pt5 = 1
$wdLineSpaceExactly = 4
$wdStatisticPages = 2
$wdExportFormatPdf = 17

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0

try {
    $doc = $word.Documents.Open($workDocx, $false, $false)

    if ($doc.Tables.Count -ge 1) {
        $coverTable = $doc.Tables.Item(1)
        foreach ($row in 1..$coverTable.Rows.Count) {
            foreach ($col in 1..$coverTable.Columns.Count) {
                $cellPara = $coverTable.Cell($row, $col).Range.Paragraphs.Item(1)
                Set-ParagraphFormat $cellPara $wdAlignParagraphCenter 0 0 0 0 $wdLineSpaceSingle 12
            }
        }
    }

    $titleCount = 0
    $inToc = $false

    $maxParagraph = [Math]::Min($doc.Paragraphs.Count, 240)
    for ($i = 1; $i -le $maxParagraph; $i++) {
        $paragraph = $doc.Paragraphs.Item($i)
        $text = Get-NormalizedText $paragraph
        if (-not $text) {
            continue
        }

        if ($text -eq "/") {
            Set-ParagraphFormat $paragraph $wdAlignParagraphCenter 0 $paragraph.SpaceAfter 0 0 $wdLineSpace1pt5 18
            continue
        }

        if ($text -eq "毕业论文") {
            Set-ParagraphFormat $paragraph $wdAlignParagraphCenter 0 12 0 0 $wdLineSpace1pt5 18
            Set-ParagraphFont $paragraph "黑体" "Times New Roman" 36 $false
            continue
        }

        if ($text -eq $metadata.title) {
            $titleCount += 1
            if ($titleCount -eq 1) {
                Set-ParagraphFormat $paragraph $wdAlignParagraphCenter 0 0 0 0 $wdLineSpaceExactly 32
                Set-ParagraphFont $paragraph "黑体" "Times New Roman" 22 $true
            }
            elseif ($titleCount -eq 2) {
                Set-ParagraphFormat $paragraph $wdAlignParagraphCenter 6 6 0 0 $wdLineSpace1pt5 18
                Set-ParagraphFont $paragraph "黑体" "Times New Roman" 15 $false
            }
            continue
        }

        if ($text -match '^\d{4}\s*年\s*\d+\s*月$') {
            Set-ParagraphFormat $paragraph $wdAlignParagraphCenter 0 0 0 0 $wdLineSpace1pt5 18
            continue
        }

        if ($text -eq "郑 重 声 明") {
            Set-ParagraphFormat $paragraph $wdAlignParagraphCenter 7.8 7.8 0 0 $wdLineSpace1pt5 18
            Set-ParagraphFont $paragraph "宋体" "Times New Roman" 22 $true
            continue
        }

        if ($text.StartsWith("本人呈交的学位论文")) {
            Set-ParagraphFormat $paragraph $wdAlignParagraphLeft 0 0 28 0 $wdLineSpace1pt5 18
            Set-ParagraphFont $paragraph "宋体" "Times New Roman" 14 $false
            continue
        }

        if ($text.StartsWith("本人签名：")) {
            Set-ParagraphFormat $paragraph $wdAlignParagraphLeft 0 0 28 0 $wdLineSpaceExactly 22
            Set-ParagraphFont $paragraph "宋体" "Times New Roman" 14 $false
            continue
        }

        if ($text -eq "摘    要") {
            Set-ParagraphFormat $paragraph $wdAlignParagraphCenter 6 6 0 0 $wdLineSpace1pt5 18
            Set-ParagraphFont $paragraph "黑体" "Times New Roman" 16 $false
            continue
        }

        if ($text.StartsWith("关键词：")) {
            Set-ParagraphFormat $paragraph $wdAlignParagraphJustify 12 0 -48 48 $wdLineSpace1pt5 18
            Set-KeywordRuns $paragraph "黑体" "宋体" "Times New Roman"
            continue
        }

        if ($text -eq $metadata.english_title) {
            Set-ParagraphFormat $paragraph $wdAlignParagraphCenter 6 6 0 0 $wdLineSpace1pt5 18
            Set-ParagraphFont $paragraph "Times New Roman" "Times New Roman" 15 $true
            continue
        }

        if ($text -eq "Abstract") {
            Set-ParagraphFormat $paragraph $wdAlignParagraphCenter 6 6 0 0 $wdLineSpace1pt5 18
            Set-ParagraphFont $paragraph "Times New Roman" "Times New Roman" 16 $true
            continue
        }

        if ($text.StartsWith("Key words:")) {
            Set-ParagraphFormat $paragraph $wdAlignParagraphLeft 12 0 -62.35 62.35 $wdLineSpace1pt5 18
            Set-KeywordRuns $paragraph "Times New Roman" "Times New Roman" "Times New Roman"
            continue
        }

        if ($text -eq "目    录") {
            $inToc = $true
            Set-ParagraphFormat $paragraph $wdAlignParagraphCenter 6 6 0 0 $wdLineSpace1pt5 18
            Set-ParagraphFont $paragraph "黑体" "Times New Roman" 16 $false
            continue
        }

        if ($inToc -and $paragraph.Range.Style.NameLocal -eq "标题 1" -and $text -match '^\d+\s') {
            $inToc = $false
        }

        if ($inToc) {
            if ($text -match '^\d+\.\d+\.\d+\s.+\t\d+$') {
                Format-TocParagraph $paragraph 3
                continue
            }
            if ($text -match '^\d+\.\d+\s.+\t\d+$') {
                Format-TocParagraph $paragraph 2
                continue
            }
            if ($text -match '^\d+\s.+\t\d+$' -or $text -match '^(参考文献|致谢|附录)\t\d+$') {
                Format-TocParagraph $paragraph 1
                continue
            }
        }
    }

    for ($sectionIndex = 3; $sectionIndex -le $doc.Sections.Count; $sectionIndex++) {
        $section = $doc.Sections.Item($sectionIndex)
        $headerPara = $section.Headers.Item(1).Range.Paragraphs.Item(1)
        Set-ParagraphFormat $headerPara $wdAlignParagraphCenter 0 0 0 0 $wdLineSpace1pt5 18
        Set-ParagraphFont $headerPara "黑体" "Times New Roman" 14 $false

        $footerPara = $section.Footers.Item(1).Range.Paragraphs.Item(1)
        Set-ParagraphFormat $footerPara $wdAlignParagraphCenter 0 0 0 0 $wdLineSpace1pt5 18
    }

    $doc.Save()
    $doc.ExportAsFixedFormat($workPdf, $wdExportFormatPdf)
    $pageCount = $doc.ComputeStatistics($wdStatisticPages)
    $doc.Close()

    Copy-Item -LiteralPath $workDocx -Destination $InputDocx -Force
    Copy-Item -LiteralPath $workPdf -Destination $OutputPdf -Force
    "pages=$pageCount"
}
finally {
    if ($word) {
        $word.Quit()
    }
}




