param(
    [string]$InputDocx = "E:\毕设_小程序上线开发_20260428_150155\docs\paper\基于LSB与DCT的图像信息隐藏及轻量深度学习检测研究与实现_论文模板终稿.docx",
    [string]$OutputPdf = "E:\毕设_小程序上线开发_20260428_150155\docs\paper\基于LSB与DCT的图像信息隐藏及轻量深度学习检测研究与实现_论文模板终稿.pdf"
)

$ErrorActionPreference = "Stop"

$root = Split-Path $PSScriptRoot -Parent
$paperDir = Join-Path $root "docs\paper"
$refPath = Join-Path $paperDir "chapters\ch07_references.md"
$ackPath = Join-Path $paperDir "chapters\ch08_acknowledgements.md"
$appendixPath = Join-Path $paperDir "chapters\ch09_appendix.md"
$workDir = "D:\CodexHome\tmp\paper_final_four_points"
New-Item -ItemType Directory -Force -Path $workDir | Out-Null
$workDocx = Join-Path $workDir "paper_work.docx"
$workPdf = Join-Path $workDir "paper_work.pdf"

Copy-Item -LiteralPath $InputDocx -Destination $workDocx -Force

$wdStory = 6
$wdPageBreak = 7
$wdCollapseStart = 1
$wdAlignLeft = 0
$wdAlignCenter = 1
$wdAlignJustify = 3
$wdLineSingle = 0
$wdLine15 = 1
$wdLineExactly = 4
$wdExportPdf = 17
$wdStatisticPages = 2

function Get-Text($paragraph) {
    return (($paragraph.Range.Text -replace "`r", "" -replace "`a", "").Trim())
}

function Get-CellText($cell) {
    $text = $cell.Range.Text
    $text = $text -replace "`r", ""
    $text = $text -replace "`a", ""
    return $text.Trim([char]7).Trim()
}

function Set-Indent($paragraph, $first, $left, $charFirst, $charLeft) {
    $paragraph.CharacterUnitFirstLineIndent = [single]$charFirst
    $paragraph.CharacterUnitLeftIndent = [single]$charLeft
    $paragraph.FirstLineIndent = [single]$first
    $paragraph.LeftIndent = [single]$left
}

function Set-Paragraph($paragraph, $align, $before, $after, $rule, $spacing) {
    $paragraph.Alignment = $align
    $paragraph.SpaceBefore = [single]$before
    $paragraph.SpaceAfter = [single]$after
    $paragraph.LineSpacingRule = $rule
    $paragraph.LineSpacing = [single]$spacing
}

function Set-Font($range, $farEast, $ascii, $size, $bold) {
    if ($farEast) {
        try { $range.Font.NameFarEast = $farEast } catch {}
    }
    if ($ascii) {
        try {
            $range.Font.NameAscii = $ascii
            $range.Font.Name = $ascii
        } catch {}
    }
    $range.Font.Size = [single]$size
    if ($null -ne $bold) {
        $range.Font.Bold = $(if ($bold) { 1 } else { 0 })
    }
}

function Format-Body($paragraph, $english) {
    Set-Paragraph $paragraph $wdAlignJustify 0 0 $wdLine15 18
    Set-Indent $paragraph 24 0 2 0
    if ($english) {
        Set-Font $paragraph.Range "Times New Roman" "Times New Roman" 12 $false
    } else {
        Set-Font $paragraph.Range "宋体" "Times New Roman" 12 $false
    }
}

function Format-Heading1($paragraph) {
    Set-Paragraph $paragraph $wdAlignCenter 6 6 $wdLine15 18
    Set-Indent $paragraph 0 0 0 0
    Set-Font $paragraph.Range "黑体" "Times New Roman" 16 $false
}

function Format-TableCaption($paragraph) {
    Set-Paragraph $paragraph $wdAlignCenter 0 0 $wdLineSingle 12
    Set-Indent $paragraph 0 0 0 0
    Set-Font $paragraph.Range "宋体" "Times New Roman" 10.5 $false
}

function Format-TocLevel1($paragraph) {
    Set-Paragraph $paragraph $wdAlignLeft 0 0 $wdLine15 18
    Set-Indent $paragraph 0 0 0 0
    Set-Font $paragraph.Range "黑体" "Times New Roman" 12 $false
}

function Format-TableCell($paragraph, $header) {
    Set-Paragraph $paragraph $wdAlignCenter 0 0 $wdLineSingle 12
    Set-Indent $paragraph 0 0 0 0
    Set-Font $paragraph.Range "宋体" "Times New Roman" 10.5 $header
}

function Add-Paragraph($doc, $selection, $text, $kind) {
    $start = $selection.Range.Start
    $selection.TypeText($text)
    $range = $doc.Range($start, $selection.Range.End)
    $paragraph = $range.Paragraphs.Item(1)
    switch ($kind) {
        "heading1" {
            try { $paragraph.Range.Style = "标题 1" } catch {}
            Format-Heading1 $paragraph
        }
        "body-cn" {
            try { $paragraph.Range.Style = "论文正文" } catch {}
            Format-Body $paragraph $false
        }
        "body-en" {
            try { $paragraph.Range.Style = "论文正文" } catch {}
            Format-Body $paragraph $true
        }
        "ref" {
            try { $paragraph.Range.Style = "参考文献" } catch {}
            Set-Paragraph $paragraph $wdAlignLeft 0 0 $wdLine15 18
            Set-Indent $paragraph -21 21 0 0
            Set-Font $paragraph.Range "宋体" "Times New Roman" 12 $false
        }
        "appendix-label" {
            Set-Paragraph $paragraph $wdAlignLeft 0 0 $wdLine15 18
            Set-Indent $paragraph 0 0 0 0
            Set-Font $paragraph.Range "黑体" "Times New Roman" 12 $false
        }
        "appendix-title-en" {
            Set-Paragraph $paragraph $wdAlignCenter 6 6 $wdLine15 18
            Set-Indent $paragraph 0 0 0 0
            Set-Font $paragraph.Range "Times New Roman" "Times New Roman" 12 $true
        }
        "appendix-title-cn" {
            Set-Paragraph $paragraph $wdAlignCenter 6 6 $wdLine15 18
            Set-Indent $paragraph 0 0 0 0
            Set-Font $paragraph.Range "黑体" "Times New Roman" 16 $false
        }
    }
    $selection.TypeParagraph()
}

function Get-MarkdownParagraphs($path) {
    $raw = Get-Content $path -Raw -Encoding UTF8
    return @($raw -split '(?:\r?\n){2,}' | Where-Object {
        $trimmed = $_.Trim()
        $trimmed -and -not $trimmed.StartsWith("#")
    } | ForEach-Object {
        ($_.Trim() -replace '\r?\n', " " -replace '`([^`]+)`', '$1')
    })
}

function Split-TableWithContinuation($doc, $tableIndex, $splitRow, $caption) {
    $table = $doc.Tables.Item($tableIndex)
    $cols = $table.Columns.Count
    $headers = @()
    for ($c = 1; $c -le $cols; $c++) {
        $headers += Get-CellText $table.Cell(1, $c)
    }

    foreach ($row in $table.Rows) {
        $row.AllowBreakAcrossPages = $false
    }
    $table.Rows.Item(1).HeadingFormat = $true
    $table.Split($table.Rows.Item($splitRow)) | Out-Null

    $newTable = $doc.Tables.Item($tableIndex + 1)
    foreach ($row in $newTable.Rows) {
        $row.AllowBreakAcrossPages = $false
    }

    $newTable.Rows.Add($newTable.Rows.Item(1)) | Out-Null
    for ($c = 1; $c -le $cols; $c++) {
        $newTable.Cell(1, $c).Range.Text = $headers[$c - 1]
        Format-TableCell $newTable.Cell(1, $c).Range.Paragraphs.Item(1) $true
    }
    $newTable.Rows.Item(1).HeadingFormat = $true

    $newTable.Rows.Add($newTable.Rows.Item(1)) | Out-Null
    if ($cols -gt 1) {
        $newTable.Cell(1, 1).Merge($newTable.Cell(1, $cols)) | Out-Null
    }
    $newTable.Cell(1, 1).Range.Text = $caption
    Format-TableCaption $newTable.Cell(1, 1).Range.Paragraphs.Item(1)
    try { $newTable.Rows.Item(1).Borders.Enable = $false } catch {}
}

function Insert-PageBreak-BeforeParagraph($paragraph) {
    $range = $paragraph.Range.Duplicate
    $range.Collapse($wdCollapseStart)
    $range.InsertBreak($wdPageBreak) | Out-Null
}

function Update-ManualTocEndEntries($doc) {
    $ackPage = $null
    $refPage = $null
    $appendixPage = $null
    for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
        $p = $doc.Paragraphs.Item($i)
        $text = Get-Text $p
        if ($p.Range.Style.NameLocal -eq "标题 1") {
            if ($text -eq "致谢") { $ackPage = $p.Range.Information(3) }
            elseif ($text -eq "参考文献") { $refPage = $p.Range.Information(3) }
            elseif ($text -eq "附    录") { $appendixPage = $p.Range.Information(3) }
        }
    }

    if ($null -eq $ackPage -or $null -eq $refPage -or $null -eq $appendixPage) {
        return
    }

    $oldRefEntry = $null
    $oldAckEntry = $null
    for ($i = 1; $i -le [Math]::Min($doc.Paragraphs.Count, 240); $i++) {
        $p = $doc.Paragraphs.Item($i)
        $text = Get-Text $p
        if ($text -match '^参考文献\t\d+$') { $oldRefEntry = $p }
        elseif ($text -match '^致谢\t\d+$') { $oldAckEntry = $p }
    }

    if ($oldRefEntry -and $oldAckEntry) {
        $oldRefEntry.Range.Text = "致谢`t$ackPage`r"
        Format-TocLevel1 $oldRefEntry
        $oldAckEntry.Range.Text = "参考文献`t$refPage`r"
        Format-TocLevel1 $oldAckEntry

        for ($i = 1; $i -le [Math]::Min($doc.Paragraphs.Count, 260); $i++) {
            $p = $doc.Paragraphs.Item($i)
            if ((Get-Text $p) -match '^参考文献\t\d+$') {
                $r = $p.Range.Duplicate
                $r.Collapse(0)
                $r.InsertAfter("附    录`t$appendixPage`r")
                $newPara = $doc.Paragraphs.Item($i + 1)
                Format-TocLevel1 $newPara
                break
            }
        }
    }
}

$ackParagraphs = Get-MarkdownParagraphs $ackPath
$refParagraphs = Get-MarkdownParagraphs $refPath
$appendixRaw = Get-Content $appendixPath -Raw -Encoding UTF8
$appendixParts = $appendixRaw -split "## 中文译文 A"
$englishParagraphs = @($appendixParts[0] -split '(?:\r?\n){2,}' | Where-Object {
    $t = $_.Trim()
    $t -and -not $t.StartsWith("#")
} | ForEach-Object { ($_.Trim() -replace '\r?\n', " ") })
$chineseParagraphs = @($appendixParts[1] -split '(?:\r?\n){2,}' | Where-Object {
    $t = $_.Trim()
    $t -and -not $t.StartsWith("#")
} | ForEach-Object { ($_.Trim() -replace '\r?\n', " ") })

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0

try {
    $doc = $word.Documents.Open($workDocx, $false, $false)

    # Process from later tables to earlier tables so table indexes stay stable.
    Split-TableWithContinuation $doc 18 8 "续表5-9 公共发布链路护栏测试结果"

    for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
        $p = $doc.Paragraphs.Item($i)
        if ((Get-Text $p) -eq "表5-5 单任务轻量 CNN 检测结果") {
            Insert-PageBreak-BeforeParagraph $p
            break
        }
    }

    Split-TableWithContinuation $doc 9 5 "续表4-4 微信小程序页面及功能说明"
    Split-TableWithContinuation $doc 3 8 "续表2-1 主要评价指标及含义"
    Split-TableWithContinuation $doc 2 5 "续表2-2 空间域与变换域隐写及检测关注点比较"

    $deleteStart = $null
    for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
        $p = $doc.Paragraphs.Item($i)
        if ((Get-Text $p) -eq "参考文献" -and $p.Range.Style.NameLocal -eq "标题 1") {
            $deleteStart = $p.Range.Start
            break
        }
    }
    if ($null -eq $deleteStart) {
        throw "未找到参考文献标题，无法重建文末顺序。"
    }
    $doc.Range($deleteStart, $doc.Content.End - 1).Delete()

    $selection = $word.Selection
    $selection.EndKey($wdStory) | Out-Null

    $selection.InsertBreak($wdPageBreak)
    Add-Paragraph $doc $selection "致谢" "heading1"
    foreach ($para in $ackParagraphs) {
        Add-Paragraph $doc $selection $para "body-cn"
    }

    $selection.InsertBreak($wdPageBreak)
    Add-Paragraph $doc $selection "参考文献" "heading1"
    foreach ($para in $refParagraphs) {
        Add-Paragraph $doc $selection $para "ref"
    }

    $selection.InsertBreak($wdPageBreak)
    Add-Paragraph $doc $selection "附    录" "heading1"
    Add-Paragraph $doc $selection "附录 A 外文文献综合摘译" "appendix-label"
    Add-Paragraph $doc $selection "Core Ideas in Image Steganography and Steganalysis" "appendix-title-en"
    foreach ($para in $englishParagraphs) {
        Add-Paragraph $doc $selection $para "body-en"
    }
    Add-Paragraph $doc $selection "中文译文 A" "appendix-label"
    Add-Paragraph $doc $selection "图像隐写与隐写分析核心思想" "appendix-title-cn"
    foreach ($para in $chineseParagraphs) {
        Add-Paragraph $doc $selection $para "body-cn"
    }

    Update-ManualTocEndEntries $doc
    $pageCount = $doc.ComputeStatistics($wdStatisticPages)
    $doc.Save()
    $doc.ExportAsFixedFormat($workPdf, $wdExportPdf)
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




