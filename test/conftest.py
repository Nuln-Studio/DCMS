import logging
import os
import time
import pytest

captured_logs = []
test_results = []
start_time = 0


class DetailedLogHandler(logging.Handler):
    def emit(self, record):
        if record.levelname in ["WARNING", "ERROR"]:
            timestamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(record.created))
            location = f"{record.filename}:{record.lineno}"
            log_entry = f"[{timestamp}] [{record.levelname}] 发生位置: {location}\n"
            log_entry += f"消息: {record.getMessage()}\n"
            if record.exc_info:
                exc_text = logging.Formatter().formatException(record.exc_info)
                log_entry += f"异常堆栈:\n{exc_text}\n"
            captured_logs.append(log_entry)


logger = logging.getLogger("DCMS")
logger.addHandler(DetailedLogHandler())


def pytest_sessionstart(session):
    global start_time
    start_time = time.time()
    test_results.clear()
    captured_logs.clear()


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.failed):
        test_results.append({
            "name": report.nodeid.split("::")[-1],
            "file": os.path.basename(report.location[0]),
            "status": report.outcome.upper(),
            "duration": report.duration,
            "call_info": f"{report.location[0]}:{report.location[1]}"
        })


def pytest_sessionfinish(session, exitstatus):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    end_time = time.time()
    total_duration = end_time - start_time
    total = len(test_results)
    passed = sum(1 for t in test_results if t["status"] == "PASSED")
    failed = total - passed

    time_str = time.strftime('%Y%m%d_%H%M%S', time.localtime(end_time))
    report_path = os.path.join(current_dir, f"TEST_REPORT_{time_str}.txt")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("            DCMS 全生态自动化综合测试报告\n")
        f.write("=" * 70 + "\n")
        f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}\n")
        f.write(f"总耗时  : {total_duration:.4f}s\n")
        f.write(f"测试总数: {total}\n")
        f.write(f"通过数量: {passed}\n")
        f.write(f"失败数量: {failed}\n")
        f.write("=" * 70 + "\n\n")

        f.write("【按模块分类耗时统计】\n")
        f.write("-" * 70 + "\n")
        modules = {}
        for t in test_results:
            mod = t["file"].replace(".py", "")
            if mod not in modules:
                modules[mod] = {"count": 0, "time": 0.0}
            modules[mod]["count"] += 1
            modules[mod]["time"] += t["duration"]

        for mod, data in modules.items():
            f.write(f"- {mod:<25} : {data['count']:>2} 个测试 | 耗时 {data['time']:.4f}s\n")
        f.write("\n")

        f.write("【全量测试用例明细】\n")
        f.write("-" * 70 + "\n")
        for t in test_results:
            status_mark = "[PASS]" if t["status"] == "PASSED" else "[FAIL]"
            f.write(f"{status_mark} {t['name']:<40} (耗时: {t['duration']:.4f}s)\n")
            f.write(f"   └─ 位置: {t['call_info']}\n")

        f.write("\n【异常与降级拦截日志 (Expected Errors)】\n")
        f.write("-" * 70 + "\n")
        if not captured_logs:
            f.write("无异常触发 (所有拦截器正常工作)\n")
        else:
            for log in captured_logs:
                f.write(f"{log}")
                f.write("-" * 70 + "\n")

    print(f"\n[Report Generated] 详细测试报告已生成: {report_path}")