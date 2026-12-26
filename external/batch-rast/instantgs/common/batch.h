// From InstantGS (github.com/jonggul2/InstantGS, commit e2a14b9, Apache 2.0), changed: see README.md.
#pragma once
#include <type_traits>
#include <utility>

constexpr int kMaxBatchViews = 4;

template <int FIRST, int LAST = kMaxBatchViews, typename F>
inline void dispatchBatch(const int b, F&& f)
{
	if constexpr (FIRST <= LAST)
	{
		if (b == FIRST)
		{
			f(std::integral_constant<int, FIRST>{});
			return;
		}
		dispatchBatch<FIRST + 1, LAST>(b, std::forward<F>(f));
	}
}
