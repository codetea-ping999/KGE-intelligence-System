# KGE-intelligence-System

![KGE Intelligence System: LLM抽出候補を検証・人の承認・履歴管理へつなぐ知識グラフの概念図](docs/assets/kge-hero.svg)

**AI の出力をそのまま確定せず、出典・検証・判断の履歴を辿る。**

Knowledge Graph Engineering（KGE）の研究用 PoC です。知識の抽出・統合・検証・バージョン管理・継続的品質保証をひとつにまとめた最小構成です。
設計の背景は [DESIGN.md](DESIGN.md) を参照してください。

## すぐ試す

以下の `make` コマンドには Python 3.12 以上・`uv`・`make` が必要です。リポジトリ同梱の架空データ・録画済み応答を使う再現可能なデモです。依存関係のセットアップ後はオフラインで動作し、Claude API のキーは不要です。

```bash
make setup      # uv で依存を固定バージョンのまま導入（初回のみネットワークが必要）
make check      # ruff + mypy(strict) + pytest
make demo       # 参照シナリオを実行して build/demo.db を作る
make qa         # 品質ゲート（不変条件・指標・golden 回帰）。違反があれば非ゼロで終了
make report     # デモの HTML レポートを build/report.html に出力
make repro      # デモを2回実行し、出力がバイト単位で一致することを確認
```

生成された `build/report.html` はブラウザで開くだけで読める、静的なレポートです（編集用UIではありません）。事実・推論・仮説、出典、レビュー待ち候補、変更履歴と品質チェックを確認できます。実データの取り込み・共有には別途、出典の権利と公開範囲の確認が必要です。

本体は [Apache-2.0](LICENSE)。CLI・Python API・RDF/PROV-O 出力を備えた研究用 PoC であり、本番運用や事実の完全性を保証するものではありません。[既知の制約](#既知の制約poc-の範囲外)も参照してください。

`uv` がない場合は `pip install -r requirements.lock && pip install -e '.[claude]'` でも動きます（Python 3.12 以上）。
Docker なら `docker build -t kge-poc . && docker run --rm kge-poc` でデモが流れます。

## 仕組み（要点）

```
文書 → Extractor → Staging(候補) → Validation Gate → Review/Policy → Commit → Reasoner
                                                                    ↘ Audit Log（ハッシュ連鎖）
```

- **LLM の出力は確定知識に直接入りません。** LLM 抽出器の出力は必ず候補（`candidate`）として隔離され、
  検証を通ったうえで `human:<名前>` のレビュアーが承認したものだけが確定します。
  この制約はレビュー処理だけでなく保存層（`Store.commit`）とデータモデルでも強制しているため、迂回できません。
- LLM が「事実」と主張しても、引用が元文書で確認できなければ **仮説に格下げ** されます。自己申告の信頼度は 0.7 で頭打ちです。
- 推論はルール（`ontology/base.yaml`）からのみ生まれ、根拠（ルールと前提）を記録します。
  前提が取り消されると、依存する推論は多段にわたって同じチェンジセットで取り消されます。
- 知識の行は追記のみで、取り消しや置き換えは新しい版の行として残ります（SQLite のトリガで更新・削除を禁止）。
  チェンジセット番号または時刻を指定して、過去の任意時点の知識を再現できます。

## CLI

```bash
export KGE_DB=build/kge.db             # 既定値
uv run kge ingest fixtures/docs/registry_v1.txt --uri registry        # ルール抽出
uv run kge ingest fixtures/docs/news_2026.txt --extractor llm          # LLM 抽出（録画応答）
uv run kge candidates                                                  # レビュー待ち一覧
uv run kge review --reviewer human:you                                 # 候補を1件ずつ承認・却下（対話）
uv run kge show                                                        # 確定知識を事実・推論・仮説に分けて表で一覧
uv run kge show C0008                                                  # 候補と検証レポート
uv run kge accept C0008 --reviewer human:you --reason "本文で確認"
uv run kge accept C0009 --reviewer human:you --reason "..." --supersede A00005   # 矛盾を解消して置換
uv run kge reject C0010 --reviewer human:you --reason "根拠なし"
uv run kge query --hypotheses          # --as-of-changeset N / --as-of 2026-10-15T00:00:00+00:00
uv run kge log                         # チェンジセット一覧
uv run kge diff 3 9                    # 2時点の差分
uv run kge impact A00003               # 影響分析（依存する推論をツリーで表示）
uv run kge retract A00003 --actor human:you --reason "..."   # 依存する推論ごと取り消し
uv run kge audit verify                # 監査ログの改ざん検査
uv run kge qa                          # 品質ゲート
uv run kge ontology                    # クラス階層・述語の特性・推論ルールの一覧
uv run kge ontology plan               # オントロジーファイルの変更が既存知識に与える影響
uv run kge ontology apply --actor human:you --reason "..."   # 変更を適用（版を記録して移行）
uv run kge ontology log                # オントロジーの版の一覧
uv run kge ontology diff 1 2           # 2つの版の差分
```

`KGE_CLOCK=fixed` を指定すると時計が固定され、実行結果が完全に再現されます。

### レビューと閲覧（人が使うコマンド）

`review`・`show`・`impact` は、人が端末で読むための表やツリーを出します。`--json` を付けると同じ内容を JSON で出します。

- **`kge review --reviewer human:<名前>`** はレビュー待ちの候補を1件ずつ表示し、`a`（承認）、`x`（矛盾する知識を置き換えて承認。矛盾があるときだけ）、`r`（却下）、`s` または空の Enter（保留）、`q`（終了）を受け付けます。承認と却下には理由が必要です。
  - 候補ごとに、主張、抽出者（LLM 由来かどうか）、申告された種別と確定時の種別（例: 引用が確認できない「事実」は仮説になる）、信頼度（上限適用後の値）、有効期間、出典と引用、検証の指摘、重複・矛盾する確定知識を表示します。
  - 承認は `kge accept` と同じ処理（`human:` の確認、承認時の再検証、矛盾の扱い）を通るので、LLM の出力がこのコマンドを経由して無検証で確定することはありません。`human:` 以外のレビュアーは終了コード 2 で拒否します。
  - 承認・却下はそれぞれ監査ログに `candidate_decided`（承認は `changeset_committed` も）として残り、セッションの終わりに、判断した候補と保留した候補を `review_session` として記録します。
  - 対象は `kge review C0008 C0010` のように指定でき、`--llm-only` で LLM 抽出の候補だけに絞れます。`--json` のときは表示と入力のやり取りを標準エラー出力に出し、標準出力には結果（`kind: review`）だけを出します。
- **`kge show`** は確定知識を事実・推論・仮説の見出しに分け、ID、主語、述語、目的語、信頼度、有効期間、記録時刻、出典（文書と版、推論ならルールと前提）、承認者を表で出します。仮説も含めて表示します。`--type fact|inference|hypothesis`（複数可）、`--subject`、`--predicate`、`--as-of-changeset`、`--as-of` で絞り込めます。`--all` は取り消し・置換済みのものも状態つきで出します。`--json` では交換形式の `knowledge` 文書です。
  `kge show A00001` や `kge show C0008` は1件をカード形式で出します（`--json` では従来どおりの JSON）。
- **`kge impact A00001`** は、その知識に依存する推論をツリーで出します。推論が影響を受ける前提を他にも持つときは「ほかの前提」として示します。以前の1行ずつの形式は `--flat` で出せます。`--json` には従来の `dependents` と `entities` に加えて、入れ子の `tree` が入ります。

```
A00001 田中アリス --works_for--> Acme社 [2019-04-01〜] (fact, conf=0.95)
├── A00008 田中アリス --works_in_country--> 日本 [2019-04-01〜] (inference, conf=0.9025, R1_work_country)
│   └── A00012 田中アリス --works_in_region--> アジア [2019-04-01〜] (inference, conf=0.8574, R2_work_region)
└── A00010 Acme社 --employs--> 田中アリス [2019-04-01〜] (inference, conf=0.95, AX_inverse_works_for_employs)

影響: 依存する推論 3 件（取り消すと同じチェンジセットで連鎖して取り消されます）
```

### 静的 HTML レポート（読み取り専用）

```
uv run kge report                                   # build/report.html に書き出す
make report                                         # デモのデータベースから build/report.html を作る
uv run kge report --as-of-changeset 5 --out build/cs5.html   # 過去の時点の知識
```

`kge report` は知識ストアの内容を1つの HTML ファイルにまとめます。CSS は埋め込み、スクリプトや外部の画像・フォント・スタイルシートは使わないので、ネットワークのない環境でもファイルを開くだけで読めます。同じストアの状態からは同じバイト列が出ます（生成時刻は書かず、表示しているチェンジセットで時点を示します）。

- 先頭に事実・推論・仮説の件数、レビュー待ちの件数、品質チェックの NG 数を出します。
- 「品質と検証」に品質チェック（`kge qa` と同じ不変条件）の結果、確定知識のスキーマ違反と同時期の矛盾、レビュー待ち候補の検証の指摘（重複・矛盾・スキーマなど、関係する確定知識へのリンクつき）を出します。
- 「確定知識」は事実・推論・仮説を別々の節に分け、色だけでなく見出しとラベルでも区別します。各項目に信頼度、有効期間、記録時刻とチェンジセット、出典（文書と版と引用、推論ならルールと前提へのリンク）、抽出者と承認者、その知識に依存する推論を出します。LLM が抽出した知識は「LLM抽出」の印と承認した人を示します。
- 「レビュー待ち（未確定）」は確定知識とは別の節で、確定していないことを明示します。LLM の出力は人が承認するまでここにだけ現れます。
- 「変更履歴」はチェンジセットの一覧です。

`--as-of-changeset` / `--as-of` は確定知識の節だけを過去の時点にします。品質と検証、レビュー待ちは常に現在の状態です。変更は CLI（`kge review` など）で行い、レポートからは変更できません。Python からは `KnowledgeGraph.report_html()` で同じ HTML を得られます。

出力先の扱い:

- `--out` が知識ストア（`--db`）や SQLite の付随ファイル（`-wal`、`-shm`、`-journal`）を指す場合は、相対パス・シンボリックリンク・ハードリンクなど別名で指定しても、また `--db` 自体がシンボリックリンクで付随ファイルが実体の横にある場合も、書き込まずに終了コード 2 で止まります。`--force` を付けても同じです。この確認はデータベースを開く前に行います。
- 既存のファイルは、以前に `kge report` が書いたレポートなら置き換えます。それ以外のファイルは `--force` を付けたときだけ上書きします。書き込みは同じディレクトリの一時ファイルを経由して置き換えるので、途中で失敗しても壊れたファイルは残りません。
- 出力先のディレクトリは一度だけ開き、確認・一時ファイルの作成・置き換えはすべてその開いたディレクトリに対して行います（POSIX の `dir_fd`）。確認の後で途中のディレクトリがシンボリックリンクに差し替えられても、知識ストアのディレクトリに書き込むことはありません。置き換えはディレクトリの項目を差し替えるだけで、既存ファイルの中身には書き込みません。
- 残るリスク: `dir_fd` が使えない環境（Windows）ではパスによる確認だけになり、確認と書き込みの間の差し替えは防げません。また、知識ストアのディレクトリ自体に他人が書き込める場合は、レポートと関係なくストアを置き換えたり消したりできるので、ストアは信頼できるユーザーだけが書き込めるディレクトリに置いてください。

レポートのファイルは所有者だけが読み書きできる権限（0600）で作ります。既存のレポートを置き換えたときも同じです（POSIX）。

**共有時の注意**: レポートには出典文書の引用、出典 URI、未承認の候補（LLM の出力を含む）、レビュアー名がそのまま入ります。外部に渡す前に、含まれる情報を共有してよいか確認してください。

## RDF / PROV-O 形式での出力

```bash
uv run kge export --format turtle --out build/kge.ttl          # 取り消し済みの記述も含む全履歴
uv run kge export --format turtle --active-only                # 確定中の知識だけ
```

各アサーションは `rdf:Statement` かつ `prov:Entity` として出力され、種別（`kgs:Fact` / `kgs:Inference` / `kgs:Hypothesis`）、信頼度、有効期間、出典（`prov:wasDerivedFrom` → 文書の版）、推論の前提とルール、抽出者（`prov:wasAttributedTo`）と承認者（`kgs:approvedBy`）、取り消し時刻（`prov:invalidatedAtTime`）を持ちます。
確定済みの事実と推論だけは素のトリプル（例: `kge:E0002 kgo:located_in kge:E0007`）としても出力するので、通常の SPARQL では確定知識だけが見えます。
オントロジーは OWL 2（`owl:Class`、`rdfs:subClassOf`、`owl:disjointWith`、`owl:inverseOf`、`owl:FunctionalProperty` など）として先頭に出力します。
IRI の基点は `--base` で変えられます。

## オントロジー

`ontology/base.yaml` には型、述語、推論ルールを書きます。型と述語には次の記述ができます。

- `subclass_of`: クラス階層。例えば `Company` は `Organization` の下位クラスなので、`works_for` の目的語になれます。`disjoint_with`（排他）は下位クラスにも継承されます。
- `inverse_of` / `symmetric` / `transitive` / `subproperty_of`: プロパティの特性です。読み込み時に `AX_` で始まる推論ルールへ変換され、導かれた知識は前提へのリンクを持つ推論として記録されます。前提を取り消すと、そこから導かれた知識も取り消されます。例えば `employs` は `works_for` の逆なので、台帳の勤務記録から「Acme社 employs 田中アリス」が導かれます。
- `functional` / `max_cardinality`: 同じ主語が同じ時期に取れる値の数の上限です。上限を超える候補は矛盾として人手のレビューに回ります。

定義に矛盾があるオントロジー（階層の循環、排他なクラス同士の下位になるクラス、逆プロパティの型が鏡像になっていないもの、など）は読み込み時に拒否されます。`uv run kge ontology` で、階層と変換後のルールを確認できます。

### オントロジーの版管理

オントロジーも知識と同じように版管理します。データベースには、その知識に適用されているオントロジーの版が記録されます（追記のみで、書き換えも削除もできません）。

- オントロジーファイルを書き換えると、そのままではデータベースを開けません。`kge ontology plan` で影響を確認し、`kge ontology apply` で適用します。
- `plan` は読み取り専用で、構造の差分（型・述語・ルール。特性から変換されたルールも含む）、新しい定義に合わなくなる記述、ルールが消えたり変わったりして取り下げる推論（連鎖を含む）、新たに生じる値の数の超過、排他になる型を持つ実体、検証結果が変わるレビュー待ち候補を示します。
- `apply` は人（`human:`）の承認と理由を必要とします。新しい版の記録、取り下げ（理由つきのチェンジセット）、推論のやり直し、レビュー待ち候補の再検証を、1つのトランザクションで行います。人が確認した事実が定義に合わなくなる場合は、`--retract-invalid` を付けない限り適用しません。値の数の超過は自動では解消せず、品質チェックで報告します。
- 各チェンジセットがどの版のもとで書かれたかを辿れるので、過去の時点の知識は当時のオントロジーで解釈できます。RDF 出力では `owl:versionIRI`、`owl:priorVersion`、版ごとの `prov:Entity` で表します。

デモの最後では、`fixtures/ontology/base_v2.yaml`（`works_in_region` を廃止し、組織の所在地域 `located_in_region` を追加）を適用します。そのため `make qa` はデモのデータベースを v2 で検査します。

## 実データ（日本企業）での検証

商用利用できる無料の公開データを取り込めます。オントロジーは `ontology/jp_companies.yaml` を使います（会社、都道府県、市区町村、法人番号、商号、本店所在地、本社、親会社、CEO、設立年）。

| データ | ライセンス | 取り込み方 |
|---|---|---|
| 国税庁 法人番号公表サイトの CSV（Unicode 版） | 公表サイトの利用規約（出典を表示すれば商用可） | `kge import houjin <file.csv>` |
| Wikidata（法人番号 P3225 で照会） | CC0 | `kge fetch wikidata --from-db --out wd.json` のあと `kge import wikidata wd.json` |

```bash
export KGE_DB=build/jp.db KGE_ONTOLOGY=ontology/jp_companies.yaml
uv run kge import houjin 23_aichi_all.csv --uri houjin:23      # 都道府県単位の CSV など
uv run kge fetch wikidata --from-db --out build/wd.json        # query.wikidata.org への接続が必要
uv run kge import wikidata build/wd.json --uri wikidata:companies
uv run kge candidates --state pending                          # 出典どうしの矛盾はレビューに回る
```

- どちらの取り込み器も、元データを行単位の正規形（`kge.datasets`）に変換してから、ふつうの資料と同じ経路で取り込みます。各候補は自分の行を引用として持つので、出典との照合、差分更新、監査はそのまま働きます。`--canonical-out` で正規形を確認できます。
- 出典をまたいだ同一企業は、名前ではなく法人番号で結びつけます（Wikidata の「トヨタ」と登記の「トヨタ自動車株式会社」は同じ実体になります）。両方の出典が同じ法人番号を述べていれば、根拠が1つの記述に追加されます。
- 法人番号 CSV の1行は、変更年月日時点の商号と本店所在地です。同じ法人の行が複数あれば、連続する有効期間になります。検索対象除外（hihyoji=1）の行は取り込みません。新しい CSV を同じ `--uri` で取り込むと、差分だけが反映されます。
- Wikidata の記述は信頼度 0.9、法人番号は 0.98 で、どちらも決定的な取り込みとして扱います。開始日がない Wikidata の商号のように期間が食い違う場合は、上書きせずに矛盾としてレビューに回します。
- `tests/data/` の CSV と JSON は形式確認用の**架空データ**です。法人番号 CSV の列の並びは公開されている仕様に合わせていますが、実ファイルではまだ確認していません。

## 実 LLM（Claude API）での抽出

```bash
uv sync --extra claude                          # anthropic SDK を追加（make setup では導入済み）
export ANTHROPIC_API_KEY=...                    # または `ant auth login` のプロファイル
uv run kge ingest fixtures/docs/news_2026.txt --extractor llm --llm claude --record
```

- 既定のモデルは `claude-opus-5-5`、effort は `medium` です（`--model` と `--effort` で変更できます）。
- 出力は JSON スキーマで構造を固定し（structured outputs）、安全性による拒否には API 側のフォールバック（`fallbacks: "default"`）を有効にしています。
- 実 LLM の応答も、録画応答と同じく候補として隔離され、検証と人の承認を経ないと確定しません。
- `--record` を付けると応答を `fixtures/llm/` に保存し、以後は `--llm replay`（既定）でネットワークなしに同じ結果を再現できます。
- 呼び出しが失敗した場合（認証情報なし、通信エラー、拒否、出力の打ち切り）は、その取り込み全体を取り消し、`ingest_failed` を監査ログに残します。再実行すれば通常どおり処理されます。

## 他のシステムへの組み込み

KGE は Python ライブラリとしても、JSON を話すコマンドとしても組み込めます。どの入口から入った知識も、同じ検証・レビュー・監査を通ります。

### Python から

公開 API は `kge.KnowledgeGraph` と、交換形式 `kge.interchange` です（それ以外のモジュールは内部実装で、版の間で変わることがあります）。

```python
from kge import KnowledgeGraph

with KnowledgeGraph.open("build/app.db", ontology="ontology/base.yaml") as kg:
    # 他システム（ここでは CRM の LLM 抽出）が見つけた記述を候補として渡す
    result = kg.submit(
        {
            "schema": "kge.interchange", "version": 1, "kind": "submission",
            "source": {"uri": "crm:note/42", "content": "田中アリスはAcme社に勤務している。"},
            "statements": [{
                "subject": "田中アリス", "subject_type": "Person",
                "predicate": "works_for", "object": "Acme社", "object_type": "Organization",
                "confidence": 0.9, "quote": "田中アリスはAcme社に勤務している。",
            }],
        },
        system="crm",          # 提出元の名前（英数字と . _ -）
        origin="llm",          # 既定値。LLM 由来は必ず人のレビュー待ちになる
    )
    for c in kg.candidates():                       # レビュー画面などに表示
        kg.accept(c.id, reviewer="human:sato", reason="CRM の原文で確認")

    rows = kg.query(predicate="works_for")          # 確定知識（as_of_changeset / as_of で過去も）
    print(kg.export_knowledge().to_json())          # 版つき JSON で出力
```

主なメソッド: `ingest_text`（組み込みの抽出器か独自の `Extractor`）、`submit`、`candidates` / `candidate`、`accept` / `reject`、`query` / `history` / `impact` / `retract`、`verify_audit` / `quality`、`export_knowledge` / `export_candidates` / `export_diff` / `export_audit`。
例外は `kge` から import できます（`ReviewError`、`UnauthorizedCommit`、`OntologyMismatch`、`InterchangeError` など）。

### 提出（submission）と LLM 出力の隔離

- 提出された記述は確定知識に直接入らず、候補として検証されます。同じ `source.uri` で再提出すると差分だけが反映されます。
- `origin="llm"`（既定）の候補は自動承認されず、`human:<名前>` の承認が必要です。引用が原文に見つからない「事実」は仮説に格下げされ、信頼度は 0.7 で頭打ちです。
- `origin="deterministic"` はルールや整備済みデータ向けです。検証を通った候補だけが自動承認され、事実には原文で確認できる引用が必要です。
- 抽出者の名前（`llm:external/<system>` / `external:<system>`）は KGE が付けます。提出文書で `extracted_by` を指定したり、`human:` を名乗ったり、推論（inference）を提出したりはできません。

### コマンドから（JSON）

`--json` を付けると、どのコマンドも標準出力に JSON を1つだけ出します（`kge --json query` と `kge query --json` は同じ）。

```bash
uv run kge submit note42.json --system crm --json        # '-' で標準入力から
uv run kge candidates --json                              # レビュー待ち（kind: candidates）
uv run kge accept C0001 --reviewer human:sato --reason "原文で確認" --json
uv run kge query --json                                   # 確定知識（kind: knowledge）
uv run kge diff 3 9 --json                                # 差分（kind: diff）
uv run kge audit log --json                               # 監査ログと改ざん検査（kind: audit_log）
uv run kge export --out build/kge.json                    # 全知識を交換形式で（以前の形は --format snapshot）
uv run kge schema > kge-interchange-v1.json               # 交換形式の JSON Schema
```

| 終了コード | 意味 |
|---|---|
| 0 | 成功 |
| 1 | 検査が不合格、または対象が見つからない（`qa`、`audit verify`、`show`、`impact`） |
| 2 | 要求が拒否された、または入力が不正（レビューの規則違反、オントロジーの不一致、読めないファイル、引数の誤り） |

エラーは標準エラー出力に出ます。`--json` のときは `{"error": {"type": "...", "message": "..."}}` の形です。

### 交換形式

すべての文書は `{"schema": "kge.interchange", "version": 1, "kind": ...}` を持ちます。`kind` は `submission`（読み込み用）と、`knowledge`・`candidates`・`diff`・`audit_log`（出力用）です。
JSON Schema は [`schemas/kge-interchange-v1.json`](schemas/kge-interchange-v1.json) にあり、テストで実装と一致することを確認しています。既存の読み手を壊す変更をするときは `version` を上げます。対応していない版の文書は、理由を示して拒否します。

## 受け入れ基準とテストの対応

| AC | 内容 | テスト |
|---|---|---|
| AC1 | 事実・推論・仮説の区別 | `tests/test_ac1_epistemic_types.py` |
| AC2 | LLM 出力の隔離 | `tests/test_ac2_llm_isolation.py` |
| AC3 | 出典・時刻・期間・信頼度、過去時点の再現 | `tests/test_ac3_provenance_time.py` |
| AC4 | スキーマ検証 | `tests/test_ac4_schema.py` |
| AC5 | 重複検出 | `tests/test_ac5_duplicates.py` |
| AC6 | 矛盾検出 | `tests/test_ac6_conflicts.py` |
| AC7 | 差分更新 | `tests/test_ac7_incremental.py` |
| AC8 | 影響分析と連鎖取り消し | `tests/test_ac8_impact.py` |
| AC9 | 監査ログと改ざん検知 | `tests/test_ac9_audit.py` |
| AC10, AC11 | 再現性、品質ゲート、CLI 一連操作 | `tests/test_ac10_ac11_reproducibility_qa.py` |
| AC12 | CLI でのレビュー・一覧・影響ツリー（表と JSON、判断ごとの監査） | `tests/test_ac12_cli_review.py` |
| AC13 | 静的 HTML レポート（種別ごとの節、出典と時刻、品質の指摘、未確定候補の分離、自己完結、再現性） | `tests/test_ac13_html_report.py` |
| フェーズ6 | RDF/PROV-O 出力、Claude API 接続と録画 | `tests/test_phase6_export.py`, `tests/test_phase6_claude_adapter.py` |
| フェーズ7a | クラス階層、プロパティ特性、カーディナリティ、OWL 出力 | `tests/test_ontology_semantics.py` |
| フェーズ7b | オントロジーの版管理、影響分析、承認つきの移行 | `tests/test_ontology_versioning.py` |
| フェーズ8 | 実データ取り込み（法人番号 CSV、Wikidata） | `tests/test_jp_companies.py` |
| 組み込み | 公開 API、交換形式、提出経路での LLM 出力の隔離、CLI の JSON 出力と終了コード | `tests/test_embedding_api.py` |

## 構成

```
ontology/base.yaml        クラス階層・述語（domain/range/関数性/時間性/逆・対称・推移）・推論ルール
src/kge/models.py         データモデルと不変条件
src/kge/store.py          SQLite ストア（追記型・版管理・コミット時の権限検査）
src/kge/validate.py       検証ゲート（スキーマ・重複・矛盾・出典）
src/kge/extract.py        ルール抽出器 / LLM 抽出器 + 録画応答リプレイ
src/kge/pipeline.py       取り込み・差分更新・レビュー・取り消し
src/kge/reason.py         前向き推論
src/kge/versioning.py     差分・影響分析
src/kge/ontology_change.py オントロジーの差分・影響分析・移行
src/kge/datasets.py       構造化データの正規形と取り込み器
src/kge/sources/          法人番号 CSV・Wikidata の変換
src/kge/audit.py          ハッシュ連鎖監査ログ
src/kge/qa.py             品質指標・不変条件チェック・golden 回帰
src/kge/export.py         RDF (Turtle) / PROV-O 出力
src/kge/llm_claude.py     Claude API アダプタと応答の録画
src/kge/views.py          端末向けの表示（知識の表・候補カード・影響ツリー）と対話レビュー
src/kge/report.py         静的 HTML レポート（kge report）
src/kge/demo.py, cli.py   参照シナリオと CLI
fixtures/                 デモ文書（架空データ）、録画済み LLM 応答、golden スナップショット
```

## 既知の制約（PoC の範囲外）

- 録画応答はプロンプトの SHA-256 先頭16桁をキーにしているため、プロンプトや文書を変えた場合は応答の再録画（`--llm claude --record`）が必要です。
- Claude API との接続は、テストでは偽のクライアントで要求の形と失敗時の動作を確認しています。実際の API 呼び出しは CI では行いません。
- 実体の統合は別名の登録（`kge alias`）までで、実体IDの付け替えは行いません。
- 同じ結論に複数の根拠がある場合、最初に見つかった根拠だけを記録します。その根拠が取り消されると、次の推論実行で別の根拠から再導出されます。
- ルール抽出器は台帳形式の定型文だけに対応しています。
- オントロジーの意味は、ルールに変換して前向き推論で扱える範囲（階層、排他、逆・対称・推移・部分プロパティ、値の数の上限）に限ります。OWL 全体の推論（存在量化や等価クラスなど）は行いません。
- 実体の型は実体そのものに記録しており、型の付与は版管理の対象ではありません。
- 実データの実体の結びつけは法人番号だけです。市区町村は「都道府県名＋市区町村名」、人は名前で識別するため、同名の別人は区別できません。
