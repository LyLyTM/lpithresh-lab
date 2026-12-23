# lpithresh-lab

Mô hình đồ chơi exact (mọi số là `Fraction`, thư viện chuẩn thuần) về
**chọn leader theo ngưỡng bằng chứng tích lũy**: mỗi episode, một
evaluator chấm hành vi lãnh đạo của từng agent thành chỉ số LPI cộng
dồn qua nhiều episode, và chỉ bổ nhiệm leader khi bằng chứng tích lũy
vượt ngưỡng. Câu hỏi của lab: cộng dồn mua được gì, ngưỡng nên đặt ở
đâu, và cơ chế này sụp ở điều kiện nào (không ai phù hợp, evaluator
thiên vị, năng lực trôi, đội đông)?

Lấy cảm hứng từ abstract của *Threshold-Based Leader Selection in
Heterogeneous LLM Agent Teams* (arXiv:2612.37485, nộp 22/12/2026).
Lab này **không tái lập** framework, chứng minh hay thí nghiệm
Blocks World for Teams của tác giả (abstract không công bố số liệu
định lượng). Mọi mô hình dưới đây do lab tự định nghĩa tường minh để
đếm được toàn bộ.

## Mô hình

- Đội 3 agent, chất lượng lãnh đạo ẩn `p_i`. Sau mỗi episode,
  evaluator phát increment LPI `x_i ∈ {+1, −1}` với
  `P(x_i = +1) = p_i` (quan sát); LPI tích lũy `S_i(t) = Σ x_i`.
  Bổ nhiệm agent `i` sau episode `t` thu lợi `g_i = p_i − 1/2` mỗi
  episode còn lại của chân trời `H = 12`; không leader thu 0. Agent
  *phù hợp* khi `g_i > 0`. Hạn bổ nhiệm `D = 8`; hoà argmax chia đều.
- Hai đội chuẩn: **GOOD** `p = (3/4, 1/2, 1/4)` (một người phù hợp)
  và **NONE** `p = (1/2, 2/5, 3/10)` (không ai phù hợp).
- Policy: bổ nhiệm ngay sau episode 1 (`immediate`), cộng dồn rồi bổ
  nhiệm argmax tại hạn (`aggregate`), ngưỡng tuyệt đối `max S_i ≥ τ`,
  ngưỡng biên `max − nhì ≥ τ`, kết hợp cả hai, hoặc không bao giờ.
  Ngưỡng không chạm tới hạn thì ở lại không leader.
- **Bayes-optimal stopping**: prior mỗi agent là người tốt nhất với
  xác suất `(1−pn)/3`, không ai phù hợp với xác suất `pn`; DP exact
  trên lịch sử LPI (bổ nhiệm ai / bỏ hẳn / chờ) cho cận trên của mọi
  policy chỉ nhìn LPI, kể cả mọi quy tắc ngưỡng.
- Biến thể: khoảng cách năng lực `δ`, nhiễu lật của evaluator,
  thiên vị evaluator cộng vào một agent, năng lực hoán đổi giữa
  chừng (cộng dồn so cửa sổ trượt/decay), cỡ đội `n = 2..10`, và
  trajectory thô có độ lớn so tóm tắt LPI chỉ giữ dấu.

## Phát hiện chính

1. **Cộng dồn mua độ chính xác nhưng bán thời gian phục vụ — bổ
   nhiệm muộn đúng hơn mà tổng lợi thấp hơn bổ nhiệm ngay.**
   Argmax LPI tích lũy chọn đúng người phù hợp 53,12% ở `t=1` lên
   84,23% ở `t=8`, 89,68% ở `t=12` (hoà ở đỉnh giảm 59,38% → 7,50%).
   Nhưng với `H=12`, `aggregate@8` chỉ còn 4 episode hưởng lợi nên
   tổng lợi kỳ vọng 0,8322, *thua* `immediate` 1,0312 dù chọn đúng
   hơn 31 điểm. Ngưỡng là cách mua cả hai: `margin2` bổ nhiệm trung
   bình ở episode 2,16, chọn đúng 71,29%, tổng lợi 1,6006 — gần gấp
   đôi aggregate. "Chờ bằng chứng mạnh" chỉ có nghĩa kèm chân trời
   còn lại sau khi bổ nhiệm.
2. **Ngưỡng biên thắng ngưỡng tuyệt đối khi có người phù hợp, thua
   thảm khi không ai phù hợp; kết hợp hai ngưỡng là điểm cân bằng.**
   Đội GOOD: `margin2` lợi 1,6006 > `abs2` 1,4528. Đội NONE:
   `margin2` vẫn bổ nhiệm người có hại 99,40% (lợi −0,6867) vì
   *luôn* có người dẫn trước người khác dù cả đội đều tệ; `abs3`
   chỉ bổ nhiệm 42,42% (−0,1600), `abs5` 9,58% (−0,0186). Biên đo
   "ai tốt hơn ai", tuyệt đối đo "đã đủ tốt chưa" — hai câu hỏi
   khác nhau, và abstract gộp chúng vào một chữ "ngưỡng".
   `abs2+m2` là quy tắc tốt nhất ở prior trung gian (mục 3).
   Lưu ý chẵn lẻ: mọi `S_i` cùng chẵn lẻ với `t` nên biên luôn chẵn;
   ngưỡng biên lẻ và chẵn kế tiếp là *cùng một policy* (đồng nhất
   thức, có test).
3. **Quy tắc ngưỡng tốt nhất chỉ đạt 64–89% giá trị Bayes tối ưu,
   và khoảng hụt lớn dần đúng lúc ngưỡng quan trọng nhất.** DP
   Bayes (cận trên mọi policy nhìn LPI): `pn=0` giá trị 1,7971,
   quy tắc tốt nhất `margin2` 1,6006 (89,1%); `pn=0,25` 1,2612 so
   `abs2+m2` 1,0763 (85,3%); `pn=0,5` 0,7686 so 0,5998 (78,0%);
   `pn=0,75` 0,3371 so `abs4` 0,2167 (64,3%). Ngưỡng tối ưu trượt
   theo prior "không ai phù hợp" (margin2 → abs2+m2 → abs4) chứ
   không cố định; một ngưỡng chỉnh trên đội chắc chắn có leader sẽ
   bổ nhiệm quá tay khi khả năng không ai phù hợp cao. Hành động
   tối ưu đầu tiên luôn là *chờ* ở mọi prior đã xét.
4. **Trong một kịch bản cố định, ngưỡng tuyệt đối tối ưu không đổi
   theo khoảng cách năng lực; thứ giết lợi ích là nhiễu evaluator.**
   Census `δ = 0,05..0,25`: `abs2` tối ưu mọi `δ`, `margin2` luôn
   hơn `abs2` ~10%, aggregate luôn thua cả hai. Nhiễu lật evaluator
   `e` nén `p` quan sát về 1/2: `e=0,2` chọn đúng tại `t=8` còn
   68,13%, `e=0,4` còn 45,44% và lợi `abs2` rơi 1,4528 → 0,3248.
   Cộng dồn không khử được nhiễu hệ thống của evaluator, nó chỉ
   trung bình hoá nhiễu độc lập.
5. **Thiên vị evaluator được cộng dồn khuếch đại thành chắc chắn
   sai.** Cộng thiên vị `b` vào agent giữa (thật `p=1/2`): `b=0,25`
   quan sát ngang người tốt nhất, chọn đúng tại `t=8` là 49,86%
   (tung đồng xu giữa hai người dẫn đầu) và cộng thêm episode
   không phá được thế hoà của trung bình quan sát. `b=0,30` quan
   sát vượt người tốt nhất: chọn đúng *giảm* theo số episode,
   41,88% ở `t=1` → 31,70% ở `t=32`. Bảo đảm "nhận diện agent tốt
   nhất với xác suất cao" hàm ý evaluator không thiên vị — điều
   kiện không kiểm chứng được từ chính LPI.
6. **Năng lực trôi biến cộng dồn thành neo giữ quá khứ: lợi kỳ vọng
   đúng bằng 0.** Người tốt nhất hoán đổi sau episode 6, quyết định
   ở `t=12`: LPI cộng dồn chọn đúng người phù hợp hiện tại 32,64%
   (thua cả episode cuối đơn độc 53,12%), lợi/episode đúng 0 do đối
   xứng. Cửa sổ 6 episode gần nhất đạt 79,92%, cửa sổ 3 đạt
   68,94%, decay 1/2 đạt 70,15%. Cộng dồn không quên chỉ đúng dưới
   giả định năng lực đứng yên; cửa sổ/decay là bảo hiểm trôi phải
   trả bằng phương sai.
7. **Đội đông vừa loãng độ chính xác vừa thổi phồng bổ nhiệm giả.**
   Một người tốt nhất `p=3/4`, còn lại `p=1/2`, `t=8`: chọn đúng
   84,95% ở `n=2` còn 48,11% ở `n=10`. Đồng thời xác suất *có người*
   từng chạm ngưỡng `τ=3` trước hạn khi mọi người đều `p=1/2` là
   64,07% ở `n=3`, 96,70% ở `n=10` — ngưỡng chỉnh cho đội 3 người
   gần như chắc chắn kích hoạt oan ở đội 10 người. Kiểm tra ngưỡng
   mỗi episode còn tự nó thổi phồng: một agent `p=1/2`, `τ=3`:
   P(từng chạm trước episode 8) = 28,91%, đúng gấp đôi
   P(ở trên ngưỡng tại episode 8) = 14,45% (optional stopping).
8. **Tóm tắt LPI chỉ giữ dấu thắng trajectory thô khi độ lớn không
   mang thông tin, và thua khi độ lớn tương quan chất lượng.**
   Episode có độ lớn 2 với xác suất 1/2: nếu độ lớn độc lập chất
   lượng, raw chọn đúng 83,20% ở `t=8` so tóm tắt dấu 84,23% —
   độ lớn là nhiễu thuần, tóm tắt là khử nhiễu, lại rẻ token hơn
   theo hằng số lab (60 so 16.000). Nếu độ lớn tương quan chất
   lượng (`p_big = (3/4, 1/2, 1/4)`), raw thắng 85,62% so 84,23%;
   tương quan ngược, raw sụp 80,32%. Khẳng định "ngang nối
   trajectory thô với overhead thấp hơn nhiều" hàm ý phần evaluator
   vứt đi không mang tín hiệu — hoặc mang nhiễu.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 20 test
python3 -m benchmarks.bench                # 8 bảng số liệu exact
```

## Giới hạn

Increment LPI nhị phân ±1 và lợi tuyến tính `p − 1/2` là lựa chọn
của lab; evaluator thật cho điểm liên tục, tương quan giữa agent
(cùng một episode khó/dễ), và leader thay đổi chính phân phối
episode sau khi bổ nhiệm — cả ba đều chưa mô hình. DP Bayes biết
prior và họ kịch bản; policy thật phải ước lượng cả hai. Token ở
mục 8 là hằng số minh hoạ của lab, không phải số đo.

## English summary

Exact rational toy models of threshold-based leader selection from
accumulated Leadership Performance Index (LPI) scores, inspired by
arXiv:2612.37485 (abstract only; no reproduction). Aggregation buys
accuracy but sells serving time — appointing at episode 8 picks
better yet earns less than appointing immediately, while a margin
threshold appoints early and earns ~2x the aggregate rule. Margin
thresholds cannot detect that nobody is suitable (99.4% harmful
appointments) where absolute thresholds can; the best threshold rule
reaches only 64–89% of the Bayes-optimal stopping value, with the
gap growing as the nobody-suitable prior rises. Evaluator bias is
amplified by aggregation into certain error, ability drift makes
cumulative LPI earn exactly zero, larger teams erode pick accuracy
while inflating false threshold crossings, and sign-only LPI
summaries beat raw magnitude exactly when magnitude is uninformative.
